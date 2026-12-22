import { mkdirSync } from 'fs';
import { spawnAndCheck } from '../lib/spawn.js';

mkdirSync('out', { recursive: true });

spawnAndCheck('node', ['build/tools/copy.js'], {
  shell: true,
  stdio: 'inherit',
});

spawnAndCheck('node', ['node_modules/rollup/dist/bin/rollup', '-c'], {
  shell: true,
  stdio: 'inherit',
});
