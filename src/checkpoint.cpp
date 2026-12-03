#include "checkpoint.hpp"

#include <cstring>
#include <fstream>
#include <memory>
#include <unordered_map>

namespace hybrid {
namespace {

// ---------------------------------------------------------------- zip (stored entries only)

uint16_t u16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | p[1] << 8); }
uint32_t u32(const uint8_t* p) { return static_cast<uint32_t>(u16(p)) | static_cast<uint32_t>(u16(p + 2)) << 16; }
uint64_t u64(const uint8_t* p) { return static_cast<uint64_t>(u32(p)) | static_cast<uint64_t>(u32(p + 4)) << 32; }

struct Entry {
    uint64_t offset;  // of the data
    uint64_t size;
};

class Zip {
public:
    explicit Zip(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw CheckpointError("cannot open " + path);
        bytes_.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        index();
    }

    const std::unordered_map<std::string, Entry>& entries() const { return entries_; }

    std::string read(const std::string& name) const {
        const Entry& entry = find(name);
        return std::string(reinterpret_cast<const char*>(bytes_.data() + entry.offset), entry.size);
    }

    const uint8_t* data(const std::string& name, uint64_t* size) const {
        const Entry& entry = find(name);
        *size = entry.size;
        return bytes_.data() + entry.offset;
    }

private:
    const Entry& find(const std::string& name) const {
        auto it = entries_.find(name);
        if (it == entries_.end()) throw CheckpointError("zip entry missing: " + name);
        return it->second;
    }

    void need(uint64_t at, uint64_t count) const {
        if (at + count > bytes_.size()) throw CheckpointError("truncated zip");
    }

    void index() {
        const uint8_t* b = bytes_.data();
        const uint64_t n = bytes_.size();
        if (n < 22) throw CheckpointError("not a zip file");
        uint64_t eocd = n - 22;
        while (u32(b + eocd) != 0x06054b50) {
            if (eocd == 0 || n - eocd > 22 + 65535) throw CheckpointError("zip end record not found");
            --eocd;
        }
        uint64_t count = u16(b + eocd + 10);
        uint64_t directory = u32(b + eocd + 16);
        if (eocd >= 20 && u32(b + eocd - 20) == 0x07064b50) {  // zip64 locator
            const uint64_t record = u64(b + eocd - 20 + 8);
            need(record, 56);
            if (u32(b + record) != 0x06064b50) throw CheckpointError("bad zip64 end record");
            count = u64(b + record + 32);
            directory = u64(b + record + 48);
        }
        uint64_t at = directory;
        for (uint64_t i = 0; i < count; ++i) {
            need(at, 46);
            if (u32(b + at) != 0x02014b50) throw CheckpointError("bad zip directory entry");
            const uint16_t method = u16(b + at + 10);
            uint64_t compressed = u32(b + at + 20), size = u32(b + at + 24);
            const uint16_t name_length = u16(b + at + 28), extra_length = u16(b + at + 30),
                           comment_length = u16(b + at + 32);
            uint64_t local = u32(b + at + 42);
            need(at + 46, name_length + extra_length);
            const std::string name(reinterpret_cast<const char*>(b + at + 46), name_length);
            // Zip64 extra field: the 0xFFFFFFFF fields follow in order size, compressed, offset.
            for (uint64_t e = at + 46 + name_length; e + 4 <= at + 46 + name_length + extra_length;) {
                const uint16_t id = u16(b + e), length = u16(b + e + 2);
                if (id == 0x0001) {
                    uint64_t f = e + 4;
                    if (size == 0xFFFFFFFF) size = u64(b + f), f += 8;
                    if (compressed == 0xFFFFFFFF) compressed = u64(b + f), f += 8;
                    if (local == 0xFFFFFFFF) local = u64(b + f);
                }
                e += 4 + length;
            }
            if (method != 0 || compressed != size) throw CheckpointError("compressed zip entry: " + name);
            need(local, 30);
            if (u32(b + local) != 0x04034b50) throw CheckpointError("bad zip local header: " + name);
            const uint64_t data = local + 30 + u16(b + local + 26) + u16(b + local + 28);
            need(data, size);
            entries_[name] = Entry{data, size};
            at += 46 + name_length + extra_length + comment_length;
        }
    }

    std::vector<uint8_t> bytes_;
    std::unordered_map<std::string, Entry> entries_;
};

// ---------------------------------------------------------------- unpickler (protocol 2 subset)

struct Value;
using Ref = std::shared_ptr<Value>;

struct Value {
    enum Kind { None, Bool, Int, Float, String, Tuple, List, Dict, Global, Storage, TensorRef, Object, Mark } kind;
    int64_t integer = 0;
    double real = 0;
    std::string text, module;               // String / Global (module, text = name) / Storage key
    std::vector<Ref> items;                 // Tuple / List / Object arguments
    std::vector<std::pair<Ref, Ref>> dict;  // Dict
    // TensorRef
    std::string storage_key;
    int64_t offset = 0;
    std::vector<int64_t> shape, stride;
    std::string dtype;  // the storage class name, e.g. FloatStorage
};

Ref make(Value::Kind kind) {
    auto value = std::make_shared<Value>();
    value->kind = kind;
    return value;
}

std::vector<int64_t> ints(const Ref& tuple) {
    if (tuple->kind != Value::Tuple) throw CheckpointError("expected a tuple of ints");
    std::vector<int64_t> out;
    for (const Ref& item : tuple->items) {
        if (item->kind != Value::Int) throw CheckpointError("expected an int");
        out.push_back(item->integer);
    }
    return out;
}

class Unpickler {
public:
    explicit Unpickler(const std::string& data) : p_(reinterpret_cast<const uint8_t*>(data.data())),
                                                  end_(p_ + data.size()) {}

    Ref load() {
        while (true) {
            const uint8_t op = byte();
            switch (op) {
            case 0x80: byte(); break;                                   // PROTO
            case '.': return pop();                                     // STOP
            case '(': stack_.push_back(make(Value::Mark)); break;       // MARK
            case '}': stack_.push_back(make(Value::Dict)); break;       // EMPTY_DICT
            case ']': stack_.push_back(make(Value::List)); break;       // EMPTY_LIST
            case ')': stack_.push_back(make(Value::Tuple)); break;      // EMPTY_TUPLE
            case 'N': stack_.push_back(make(Value::None)); break;       // NONE
            case 0x88: case 0x89: {                                     // NEWTRUE / NEWFALSE
                Ref v = make(Value::Bool);
                v->integer = op == 0x88;
                stack_.push_back(v);
                break;
            }
            case 'K': push_int(byte()); break;                          // BININT1
            case 'M': push_int(u16(take(2))); break;                    // BININT2
            case 'J': push_int(static_cast<int32_t>(u32(take(4)))); break;  // BININT
            case 0x8a: {                                                // LONG1
                const uint8_t n = byte();
                const uint8_t* b = take(n);
                int64_t v = 0;
                for (int i = n - 1; i >= 0; --i) v = (v << 8) | b[i];
                if (n && n < 8 && (b[n - 1] & 0x80)) v -= int64_t{1} << (8 * n);
                push_int(v);
                break;
            }
            case 'G': {                                                 // BINFLOAT (big-endian double)
                const uint8_t* b = take(8);
                uint64_t bits = 0;
                for (int i = 0; i < 8; ++i) bits = (bits << 8) | b[i];
                Ref v = make(Value::Float);
                std::memcpy(&v->real, &bits, 8);
                stack_.push_back(v);
                break;
            }
            case 'X': push_string(u32(take(4))); break;                 // BINUNICODE
            case 0x8c: push_string(byte()); break;                      // SHORT_BINUNICODE
            case 'U': push_string(byte()); break;                       // SHORT_BINSTRING
            case 'T': push_string(u32(take(4))); break;                 // BINSTRING
            case 'q': memo_[byte()] = top(); break;                     // BINPUT
            case 'r': memo_[u32(take(4))] = top(); break;               // LONG_BINPUT
            case 0x94: memo_[memo_.size()] = top(); break;              // MEMOIZE
            case 'h': stack_.push_back(memo(byte())); break;            // BINGET
            case 'j': stack_.push_back(memo(u32(take(4)))); break;      // LONG_BINGET
            case 'c': {                                                 // GLOBAL
                Ref v = make(Value::Global);
                v->module = line();
                v->text = line();
                stack_.push_back(v);
                break;
            }
            case 't': {                                                 // TUPLE
                Ref v = make(Value::Tuple);
                v->items = since_mark();
                stack_.push_back(v);
                break;
            }
            case 0x85: case 0x86: case 0x87: {                          // TUPLE1 / TUPLE2 / TUPLE3
                Ref v = make(Value::Tuple);
                const int n = op - 0x84;
                v->items.assign(stack_.end() - n, stack_.end());
                stack_.resize(stack_.size() - n);
                stack_.push_back(v);
                break;
            }
            case 'a': {                                                 // APPEND
                Ref item = pop();
                top()->items.push_back(item);
                break;
            }
            case 'e': {                                                 // APPENDS
                std::vector<Ref> items = since_mark();
                Ref list = top();
                list->items.insert(list->items.end(), items.begin(), items.end());
                break;
            }
            case 's': {                                                 // SETITEM
                Ref value = pop(), key = pop();
                set_item(top(), key, value);
                break;
            }
            case 'u': {                                                 // SETITEMS
                std::vector<Ref> items = since_mark();
                Ref dict = top();
                for (size_t i = 0; i + 1 < items.size(); i += 2) set_item(dict, items[i], items[i + 1]);
                break;
            }
            case 'b': pop(); break;                                     // BUILD: object state is not needed
            case 'Q': stack_.push_back(persistent(pop())); break;       // BINPERSID
            case 'R': {                                                 // REDUCE
                Ref args = pop(), callable = pop();
                stack_.push_back(reduce(callable, args));
                break;
            }
            case 0x81: {                                                // NEWOBJ
                Ref args = pop(), cls = pop();
                stack_.push_back(reduce(cls, args));
                break;
            }
            default:
                throw CheckpointError("unsupported pickle opcode " + std::to_string(op));
            }
        }
    }

private:
    uint8_t byte() { return *take(1); }

    const uint8_t* take(size_t n) {
        if (static_cast<size_t>(end_ - p_) < n) throw CheckpointError("truncated pickle");
        const uint8_t* at = p_;
        p_ += n;
        return at;
    }

    std::string line() {
        std::string out;
        for (char c; (c = static_cast<char>(byte())) != '\n';) out += c;
        return out;
    }

    void push_int(int64_t v) {
        Ref r = make(Value::Int);
        r->integer = v;
        stack_.push_back(r);
    }

    void push_string(size_t n) {
        Ref r = make(Value::String);
        r->text.assign(reinterpret_cast<const char*>(take(n)), n);
        stack_.push_back(r);
    }

    Ref top() {
        if (stack_.empty()) throw CheckpointError("pickle stack underflow");
        return stack_.back();
    }

    Ref pop() {
        Ref r = top();
        stack_.pop_back();
        return r;
    }

    Ref memo(uint64_t key) {
        auto it = memo_.find(key);
        if (it == memo_.end()) throw CheckpointError("pickle memo miss");
        return it->second;
    }

    std::vector<Ref> since_mark() {
        size_t mark = stack_.size();
        while (mark > 0 && stack_[mark - 1]->kind != Value::Mark) --mark;
        if (mark == 0) throw CheckpointError("pickle mark missing");
        std::vector<Ref> items(stack_.begin() + mark, stack_.end());
        stack_.resize(mark - 1);
        return items;
    }

    static void set_item(const Ref& dict, const Ref& key, const Ref& value) {
        if (dict->kind == Value::Dict) dict->dict.emplace_back(key, value);  // other objects: ignored
    }

    // ('storage', <torch XStorage>, key, location, numel)
    static Ref persistent(const Ref& id) {
        if (id->kind != Value::Tuple || id->items.size() < 3 || id->items[0]->text != "storage") {
            throw CheckpointError("unknown persistent id");
        }
        Ref storage = make(Value::Storage);
        storage->text = id->items[2]->text;
        storage->module = id->items[1]->kind == Value::Global ? id->items[1]->text : "";
        return storage;
    }

    static Ref reduce(const Ref& callable, const Ref& args) {
        if (callable->kind == Value::Global && callable->module == "collections" && callable->text == "OrderedDict") {
            return make(Value::Dict);
        }
        if (callable->kind == Value::Global && callable->module == "torch._utils" &&
            callable->text == "_rebuild_tensor_v2") {
            if (args->items.size() < 4 || args->items[0]->kind != Value::Storage) {
                throw CheckpointError("bad tensor record");
            }
            Ref tensor = make(Value::TensorRef);
            tensor->storage_key = args->items[0]->text;
            tensor->dtype = args->items[0]->module;
            tensor->offset = args->items[1]->integer;
            tensor->shape = ints(args->items[2]);
            tensor->stride = ints(args->items[3]);
            return tensor;
        }
        Ref object = make(Value::Object);
        object->items = {callable, args};
        return object;
    }

    const uint8_t* p_;
    const uint8_t* end_;
    std::vector<Ref> stack_;
    std::unordered_map<uint64_t, Ref> memo_;
};

}  // namespace

std::map<std::string, Tensor> read_state_dict(const std::string& path, const std::string& key) {
    Zip zip(path);
    std::string prefix;
    for (const auto& [name, entry] : zip.entries()) {
        const size_t at = name.rfind("/data.pkl");
        if (at != std::string::npos && at + 9 == name.size()) prefix = name.substr(0, at);
    }
    if (prefix.empty()) throw CheckpointError("no data.pkl in " + path);
    const Ref root = Unpickler(zip.read(prefix + "/data.pkl")).load();
    if (root->kind != Value::Dict) throw CheckpointError("checkpoint root is not a dict");
    Ref state;
    for (const auto& [k, v] : root->dict) {
        if (k->kind == Value::String && k->text == key) state = v;
    }
    if (!state || state->kind != Value::Dict) throw CheckpointError("no state dict under '" + key + "'");
    std::map<std::string, Tensor> out;
    for (const auto& [k, v] : state->dict) {
        if (k->kind != Value::String || v->kind != Value::TensorRef) continue;
        if (v->dtype != "FloatStorage") throw CheckpointError(k->text + ": only float32 tensors are supported");
        Tensor tensor;
        tensor.shape = v->shape;
        int64_t expected = 1;  // contiguous strides, last dimension fastest
        for (size_t d = v->shape.size(); d-- > 0;) {
            if (v->shape[d] != 1 && v->stride[d] != expected) throw CheckpointError(k->text + ": not contiguous");
            expected *= v->shape[d];
        }
        uint64_t bytes = 0;
        const uint8_t* data = zip.data(prefix + "/data/" + v->storage_key, &bytes);
        const uint64_t begin = static_cast<uint64_t>(v->offset) * 4, length = static_cast<uint64_t>(expected) * 4;
        if (begin + length > bytes) throw CheckpointError(k->text + ": storage too small");
        tensor.data.resize(static_cast<size_t>(expected));
        std::memcpy(tensor.data.data(), data + begin, length);  // little-endian host assumed (x86)
        out.emplace(k->text, std::move(tensor));
    }
    return out;
}

}  // namespace hybrid
