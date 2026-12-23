// Raycast-inspired zero-dependency Command Palette (Ctrl+K / Cmd+K)
// Provides instant keyboard navigation across all ViT Attention Lab instruments.

export interface PaletteCommand {
  id: string;
  label: string;
  group: string;
  shortcut?: string;
  run: () => void;
}

export class CommandPalette {
  private backdrop: HTMLDivElement;
  private input: HTMLInputElement;
  private list: HTMLDivElement;
  private commands: PaletteCommand[] = [];
  private filtered: PaletteCommand[] = [];
  private activeIdx = 0;
  private isOpen = false;

  constructor(commands: PaletteCommand[]) {
    this.commands = commands;

    this.backdrop = document.createElement('div');
    this.backdrop.className = 'cmd-backdrop';
    this.backdrop.setAttribute('role', 'dialog');
    this.backdrop.setAttribute('aria-modal', 'true');
    this.backdrop.setAttribute('aria-label', 'Command palette');

    const modal = document.createElement('div');
    modal.className = 'cmd-modal';

    const searchRow = document.createElement('div');
    searchRow.className = 'cmd-search-row';

    this.input = document.createElement('input');
    this.input.type = 'text';
    this.input.className = 'cmd-input';
    this.input.placeholder = 'Jump to layer, mode, sample, or action…';
    this.input.autocomplete = 'off';

    const escHint = document.createElement('kbd');
    escHint.className = 'kbd';
    escHint.textContent = 'ESC';

    searchRow.append(this.input, escHint);

    this.list = document.createElement('div');
    this.list.className = 'cmd-list';

    modal.append(searchRow, this.list);
    this.backdrop.appendChild(modal);
    document.body.appendChild(this.backdrop);

    this.bindEvents();
  }

  private bindEvents() {
    this.backdrop.addEventListener('click', (e) => {
      if (e.target === this.backdrop) this.close();
    });

    this.input.addEventListener('input', () => {
      this.activeIdx = 0;
      this.render();
    });

    this.input.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        this.close();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        if (this.filtered.length > 0) {
          this.activeIdx = (this.activeIdx + 1) % this.filtered.length;
          this.render();
        }
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        if (this.filtered.length > 0) {
          this.activeIdx = (this.activeIdx - 1 + this.filtered.length) % this.filtered.length;
          this.render();
        }
      } else if (e.key === 'Enter') {
        e.preventDefault();
        const cmd = this.filtered[this.activeIdx];
        if (cmd) {
          this.close();
          cmd.run();
        }
      }
    });

    window.addEventListener('keydown', (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (this.isOpen) this.close();
        else this.open();
      } else if (e.key === 'Escape' && this.isOpen) {
        this.close();
      }
    });
  }

  open() {
    this.isOpen = true;
    this.input.value = '';
    this.activeIdx = 0;
    this.render();
    this.backdrop.classList.add('open');
    requestAnimationFrame(() => this.input.focus());
  }

  close() {
    this.isOpen = false;
    this.backdrop.classList.remove('open');
  }

  private render() {
    const q = this.input.value.trim().toLowerCase();
    this.filtered = q
      ? this.commands.filter(
          (c) =>
            c.label.toLowerCase().includes(q) ||
            c.group.toLowerCase().includes(q)
        )
      : [...this.commands];

    this.list.replaceChildren();
    if (this.filtered.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'cmd-empty';
      empty.textContent = 'No matching commands.';
      this.list.appendChild(empty);
      return;
    }

    this.filtered.forEach((cmd, idx) => {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = idx === this.activeIdx ? 'cmd-item active' : 'cmd-item';

      const left = document.createElement('div');
      left.className = 'cmd-item-left';
      const grp = document.createElement('span');
      grp.className = 'cmd-group';
      grp.textContent = cmd.group;
      const lbl = document.createElement('span');
      lbl.textContent = cmd.label;
      left.append(grp, lbl);

      row.appendChild(left);
      if (cmd.shortcut) {
        const kbd = document.createElement('kbd');
        kbd.className = 'kbd';
        kbd.textContent = cmd.shortcut;
        row.appendChild(kbd);
      }

      row.addEventListener('pointerenter', () => {
        this.activeIdx = idx;
        this.list.querySelectorAll('.cmd-item').forEach((el, i) => {
          el.classList.toggle('active', i === idx);
        });
      });

      row.addEventListener('click', () => {
        this.close();
        cmd.run();
      });

      this.list.appendChild(row);
    });
  }
}
