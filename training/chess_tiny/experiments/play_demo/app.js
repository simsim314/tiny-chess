const board = document.querySelector('#board');
const sideButtons = [...document.querySelectorAll('[data-side]')];
const restart = document.querySelector('#restart');
const statusLine = document.querySelector('#status');
const detail = document.querySelector('#detail');
const checkpoint = document.querySelector('#checkpoint');
const choice = document.querySelector('#checkpoint-choice');
const choiceLabel = document.querySelector('#checkpoint-choice-label');
let chosen = null;
const title = document.querySelector('#game-title');
const modelRule = document.querySelector('#model-rule');
const candidateList = document.querySelector('#candidate-list');
const candidateSummary = document.querySelector('#candidate-summary');
const candidateRows = document.querySelector('#candidate-rows');

const files = 'abcdefgh';
const glyphs = {p: '♟', n: '♞', b: '♝', r: '♜', q: '♛', k: '♚'};
const names = {p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king'};
let game = null;
let selected = null;
let pending = false;
let pendingSide = null;
let error = '';

const notation = square => files[square % 8] + (1 + Math.floor(square / 8));
const describe = move => move.map(notation).join(' to ');

function span(className, value) {
  const element = document.createElement('span');
  element.className = className;
  element.textContent = value;
  element.setAttribute('aria-hidden', 'true');
  return element;
}

function render(focusSquare) {
  const side = pendingSide ?? game?.side ?? 'white';
  for (const button of sideButtons) {
    button.setAttribute('aria-pressed', String(button.dataset.side === side));
    button.disabled = pending;
  }
  restart.disabled = pending;

  const playable = !pending && game && !game.outcome && game.model.available !== 0;
  const targets = game?.legal[selected] ?? [];
  const cells = document.createDocumentFragment();
  const tabSquare = focusSquare ?? selected ?? Number(Object.keys(game?.legal ?? {})[0] ?? 0);
  const orientation = game?.side ?? side;
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const square = orientation === 'white' ? (7 - row) * 8 + col : row * 8 + 7 - col;
      const piece = game?.pieces[square] ?? '.';
      const ownSource = playable && Boolean(game.legal[square]);
      const isTarget = playable && targets.includes(square);
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'square';
      button.dataset.square = square;
      button.dataset.playable = String(Boolean(ownSource || isTarget));
      button.tabIndex = square === tabSquare ? 0 : -1;
      const occupant = piece === '.' ? '' : `${piece === piece.toUpperCase() ? 'White' : 'Black'} ${names[piece.toLowerCase()]}`;
      button.setAttribute('aria-label', [notation(square), occupant, isTarget ? 'legal destination' : ''].filter(Boolean).join(', '));
      button.setAttribute('aria-disabled', String(!ownSource && !isTarget));
      button.setAttribute('aria-pressed', String(selected === square));
      button.classList.toggle('dark', (row + col) % 2 === 1);
      button.classList.toggle('last', Boolean(game?.lastMove?.includes(square)));
      button.classList.toggle('illegal', Boolean(game?.modelIllegal && game.modelMove.includes(square)));
      button.classList.toggle('selected', selected === square);
      button.classList.toggle('target', Boolean(isTarget));
      button.classList.toggle('occupied', Boolean(occupant));
      if (occupant) {
        const color = piece === piece.toUpperCase() ? 'white' : 'black';
        button.append(span(`piece ${color}`, glyphs[piece.toLowerCase()]));
      }
      if (col === 0) button.append(span('coord rank', notation(square)[1]));
      if (row === 7) button.append(span('coord file', notation(square)[0]));
      cells.append(button);
    }
  }
  board.replaceChildren(cells);
  if (focusSquare != null) board.querySelector(`[data-square="${focusSquare}"]`)?.focus({preventScroll: true});

  if (game) {
    const {blocks, positions, pairs, policy, width=128, available, total, specialist, currentSpecialist} = game.model;
    const number = new Intl.NumberFormat();
    if (policy === 'expert-system') {
      const label = game.model.architecture === 'move-value-residual-experts32x12-bins32'
        ? `Residual experts · ${Math.round((game.model.parameters ?? 0) / 1000)}K weights`
        : 'Gated 64-expert value system';
      title.textContent = label;
      document.title = `${label} · chess-tiny`;
      const time = value => value ? new Date(value).toLocaleTimeString() : '—';
      const choices = game.model.choices || [];
      choiceLabel.hidden = choices.length < 2;
      const described = {latest: 'Latest — newest training checkpoint', start: 'Starting model — before reinforcement'};
      choice.replaceChildren(...choices.map(({key, label}) => {
        const option = document.createElement('option');
        option.value = key;
        option.textContent = described[key] ?? (key === 'best' ? `${label} — strongest so far vs Stockfish` : label);
        option.selected = key === game.model.choice;
        return option;
      }));
      const best = game.model.best;
      const name = choices.find(({key}) => key === game.model.choice)?.label ?? 'Checkpoint';
      checkpoint.textContent = `${name} · ${number.format(game.model.positions ?? 0)} positions trained · ` +
        (!['latest', 'start'].includes(game.model.choice) && Number.isFinite(best?.elo) ? `${number.format(Math.round(best.elo))} CCRL blitz Elo (rated game by game vs Stockfish, depth 2 = 1725) after ${number.format(best.games_played)} games · ` : '') +
        `saved ${time(game.model.saved_at)} · loaded at game start ${time(game.model.loaded_at)}`;
      modelRule.textContent = 'Every legal move is scored by 1 \u2212 V(resulting board) from one network; the best single move is played. Choose a model above; New game loads its newest file.';
    } else if (policy === 'piece-count' || policy === 'material-cluster' || policy === 'cluster-ensemble') {
      const label = {'piece-count': 'Piece-count models', 'material-cluster': 'Material-cluster models',
                     'cluster-ensemble': 'Material-cluster ensemble'}[policy];
      title.textContent = label;
      document.title = `${label} · chess-tiny`;
      const details = [`${label} · ${available}/${total} checkpoints available`];
      if (game.model.loaded != null) details.push(`${game.model.loaded} loaded`);
      if (specialist) details.push(`Last move scored by ${specialist}`);
      if (currentSpecialist && currentSpecialist !== specialist) details.push(`Current board: ${currentSpecialist}`);
      checkpoint.textContent = details.join(' · ');
      modelRule.textContent = policy === 'cluster-ensemble'
        ? 'Each legal move is scored by the model of its resulting board\u2019s material cluster; the best single move is played.'
        : 'One model scores the whole move list. The new board determines which model scores the next list.';
    } else {
      checkpoint.textContent = policy === 'value' ? `${width}D value evaluator · ${number.format(pairs)} pairs trained` :
        `${policy === 'auxiliary' ? 'Auxiliary heads' : 'Main heads'} · ${blocks}-block checkpoint · ${number.format(positions)} positions trained`;
      if (policy === 'value') modelRule.textContent = 'The evaluator scores every legal successor and plays the highest predicted delta.';
    }
  }
  const candidates = game?.modelCandidates ?? [];
  document.querySelector('#candidate-score').textContent =
    ['cluster-ensemble', 'expert-system'].includes(game?.model.policy) ? 'Win score (%)' : 'Predicted Δ (pp)';
  candidateList.hidden = !candidates.length;
  candidateSummary.textContent = `${candidates.length} scored legal moves`;
  candidateRows.replaceChildren(...candidates.map(({move, delta}, index) => {
    const row = document.createElement('tr');
    const name = document.createElement('td');
    const score = document.createElement('td');
    name.textContent = move.map(notation).join('–');
    score.textContent = (100 * delta).toFixed(2);
    if (index === 0) row.className = 'chosen';
    row.append(name, score);
    return row;
  }));
  if (pending) {
    statusLine.textContent = !pendingSide || pendingSide === 'black' ? 'Model is thinking…' : 'Starting game…';
    detail.textContent = '';
  } else if (error) {
    statusLine.textContent = 'Game request failed';
    detail.textContent = error;
  } else if (game?.modelIllegal) {
    statusLine.textContent = 'Model made an illegal move';
    const [source] = game.modelMove;
    detail.textContent = `Attempted ${describe(game.modelMove)}. ` +
      (game.modelIllegal === 'source' ? `${notation(source)} has no legal moves.` : 'Illegal destination.');
  } else if (game?.outcome) {
    statusLine.textContent = game.outcome === 'draw' ? 'Draw' : game.outcome === game.side ? 'You win' : 'Model wins';
    detail.textContent = game.outcome === 'draw' ? 'No moves are available.' : 'A king was captured.';
  } else if (game?.model.available === 0) {
    statusLine.textContent = 'Waiting for model checkpoints';
    detail.textContent = 'Start a new game after the first checkpoint is saved.';
  } else if (game) {
    statusLine.textContent = 'Your move';
    detail.textContent = selected != null ? `Choose a destination for ${notation(selected)}.` :
      game.modelMove ? `Model played ${describe(game.modelMove)}.` : 'Select a piece to move.';
  }
}

async function send(path, data, focusSquare) {
  if (pending) return;
  const focused = document.activeElement;
  pending = true;
  pendingSide = path === '/api/game' ? data.side : null;
  error = '';
  selected = null;
  render();
  try {
    const response = await fetch(path, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Try starting a new game.');
    game = result;
  } catch (failure) {
    error = failure instanceof Error ? failure.message : 'Try starting a new game.';
  } finally {
    pending = false;
    pendingSide = null;
    render(focusSquare);
    if (focusSquare == null && focused !== document.body) focused.focus({preventScroll: true});
  }
}

function start(side) {
  send('/api/game', {side, checkpoint: chosen ?? undefined});
}

board.addEventListener('click', event => {
  const cell = event.target.closest('[data-square]');
  if (!cell || pending || !game || game.outcome || game.model.available === 0) return;
  const square = Number(cell.dataset.square);
  if (game.legal[selected]?.includes(square)) {
    send('/api/move', {side: game.side, fen: game.fen, from: selected, to: square, checkpoint: game.model.choice}, square);
  } else if (selected === square || game.legal[square]) {
    selected = selected === square ? null : square;
    error = '';
    render(square);
  }
});

board.addEventListener('keydown', event => {
  const cell = event.target.closest('[data-square]');
  if (!cell) return;
  const direction = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[event.key];
  if (!direction) return;
  event.preventDefault();
  const cells = [...board.children];
  const index = cells.indexOf(cell);
  const row = Math.floor(index / 8) + direction[0];
  const col = index % 8 + direction[1];
  if (row < 0 || row > 7 || col < 0 || col > 7) return;
  const target = cells[row * 8 + col];
  board.querySelector('[tabindex="0"]').tabIndex = -1;
  target.tabIndex = 0;
  target.focus();
});

for (const button of sideButtons) {
  button.addEventListener('click', () => {
    if (game?.side !== button.dataset.side) start(button.dataset.side);
  });
}
restart.addEventListener('click', () => start(game?.side ?? 'white'));
choice.addEventListener('change', () => {
  chosen = choice.value;
  start(game?.side ?? 'white');
});
start('white');
