import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import semanticRelease from 'semantic-release';
import { imagePlugin, releaseOptions } from './release.mjs';

test('release history isolates fork updates and keeps conventional Better Faces commits', async t => {
  const cwd = mkdtempSync(join(tmpdir(), 'spbf-release-'));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const git = (...args) => execFileSync('git', args, { cwd, encoding: 'utf8' }).trim();
  const commit = message => git('commit', '--allow-empty', '-m', message);
  const repositoryUrl = 'https://git.invalid/example/better-faces.git';
  git('init', '-b', 'main');
  git('config', 'user.name', 'Test');
  git('config', 'user.email', 'test@example.org');
  git('init', '--bare', '-b', 'main', 'remote.git');
  git('config', 'url.file://' + cwd + '/remote.git.insteadOf', repositoryUrl);
  git('remote', 'add', 'origin', repositoryUrl);
  const commands = [];
  const preview = async (dryRun = true) => {
    git('push', '--tags', 'origin', 'main');
    const result = await semanticRelease({
      ...releaseOptions, repositoryUrl, ci: false, dryRun,
      plugins: [imagePlugin('ghcr.io/example/better-faces', 'sha256:example', (cmd, args) => { commands.push([cmd, ...args]); })],
    }, { cwd, env: { PATH: process.env.PATH, HOME: cwd } });
    return result && result.nextRelease;
  };

  function setVersion(version) {
    writeFileSync(join(cwd, 'pyproject.toml'), '[project]\nversion = "' + version + '"\n');
    git('add', 'pyproject.toml');
  }
  setVersion('0.29.0');
  commit('feat: inherited feature');
  git('tag', 'v99.0.0');
  git('branch', 'upstream');
  commit('feat: headless releases');
  const first = await preview(false);
  assert.equal(first.gitTag, 'spbf-1.0.0');
  assert.match(first.notes, /image: ghcr.io\/example\/better-faces:1.0.0/);
  assert.deepEqual(commands, [[
    'docker', 'buildx', 'imagetools', 'create', '--prefer-index=false',
    '--tag', 'ghcr.io/example/better-faces:1.0.0', '--tag', 'ghcr.io/example/better-faces:latest',
    'ghcr.io/example/better-faces@sha256:example',
  ]]);
  assert.equal(git('rev-parse', first.gitTag), git('rev-parse', 'HEAD'));
  assert.equal(await preview(false), false);
  assert.equal(commands.length, 1);
  commit('docs: clarify deployment');
  assert.equal(await preview(), false);

  function sync(message, version) {
    git('switch', '-q', 'upstream');
    if (version) setVersion(version);
    commit(message);
    git('switch', '-q', 'main');
    git('merge', '--no-ff', 'upstream', '-m', "Merge branch 'fdebijl:main' into main");
  }

  sync('docs: clarify upstream settings');
  assert.equal(await preview(), false);
  sync('fix: inherited fix');
  assert.equal((await preview(false)).version, '1.0.1');
  sync('feat: inherited feature');
  assert.equal((await preview(false)).version, '1.1.0');
  sync('feat: inherited change\n\nBREAKING CHANGE: upstream incompatibility');
  const breaking = await preview(false);
  assert.equal(breaking.version, '2.0.0');
  assert.match(breaking.notes, /sync Synopticon/);
  assert.doesNotMatch(breaking.notes, /inherited change/);

  sync('chore: release v0.29.1', '0.29.1');
  assert.equal((await preview()).version, '2.0.1');
  commit('feat: support another detector');
  assert.equal((await preview(false)).version, '2.1.0');
  sync('chore: release v0.30.0', '0.30.0');
  assert.equal((await preview(false)).version, '2.2.0');
  sync('chore: release v1.0.0', '1.0.0');
  assert.equal((await preview(false)).version, '3.0.0');
  sync('feat(cli)!: replace command names', '1.0.1');
  assert.equal((await preview(false)).version, '4.0.0');
  sync('fix: small upstream change');
  commit('feat(cli)!: change Better Faces commands');
  assert.equal((await preview()).version, '5.0.0');
});
