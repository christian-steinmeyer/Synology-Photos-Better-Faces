import { execFileSync } from 'node:child_process';
import { analyzeCommits } from '@semantic-release/commit-analyzer';
import { generateNotes } from '@semantic-release/release-notes-generator';

const git = (cwd, ...args) => execFileSync('git', args, { cwd, encoding: 'utf8' }).trim();

function upstreamVersion(cwd, revision) {
  const file = git(cwd, 'show', revision + ':pyproject.toml');
  const project = file.split(/^\[project\]\s*$/m)[1]?.split(/^\[/m)[0];
  return project?.match(/^version\s*=\s*["'](\d+\.\d+\.\d+)["']/m)?.[1];
}

function versionBump(before, after) {
  if (!before || !after) return null;
  const previous = before.split('.').map(Number);
  const next = after.split('.').map(Number);
  const changed = next.findIndex((value, i) => value !== previous[i]);
  return changed >= 0 && next[changed] > previous[changed]
    ? ['major', 'minor', 'patch'][changed] : null;
}

async function releaseCommits(config, context) {
  const { cwd, commits, lastRelease } = context;
  // The initial release includes the entire inherited Synopticon history.
  if (!lastRelease.gitHead) {
    return [{ hash: git(cwd, 'rev-parse', 'HEAD'), message: 'feat: first versioned Better Faces CPU image' }];
  }

  const merges = git(cwd, 'log', '--first-parent', '--merges', '--format=%H %s',
    lastRelease.gitHead + '..HEAD');
  const imported = new Set();
  const updates = new Map();
  for (const line of merges.split('\n')) {
    const [hash, ...words] = line.split(' ');
    if (!/^Merge (?:branch|remote-tracking branch) '(?:fdebijl:main|upstream\/main)'/.test(words.join(' '))) continue;
    // Only consider commits introduced by this merge, once per sync.
    const tip = git(cwd, 'rev-parse', hash + '^2');
    const ids = new Set(git(cwd, 'rev-list', hash + '^1..' + tip).split('\n'));
    for (const id of ids) imported.add(id);
    const upstream = commits.filter(c => ids.has(c.hash));
    const signal = await analyzeCommits(config, { ...context, commits: upstream });
    const before = upstreamVersion(cwd, hash + '^1');
    const after = upstreamVersion(cwd, hash);
    const declared = versionBump(before, after);
    const bump = ['major', 'minor', 'patch'].find(type => type === signal || type === declared);
    if (!bump) continue;
    const prefix = { major: 'feat(upstream)!', minor: 'feat(upstream)', patch: 'fix(upstream)' };
    const detail = declared ? before + ' → ' + after : tip.slice(0, 12);
    updates.set(hash, prefix[bump] + ': sync Synopticon at ' + detail);
  }
  return commits.filter(c => !imported.has(c.hash)).map(c =>
    updates.has(c.hash) ? { ...c, message: updates.get(c.hash) } : c);
}

export function imagePlugin(image, digest, execute = execFileSync) {
  return {
    async analyzeCommits(config, context) {
      return analyzeCommits(config, { ...context, commits: await releaseCommits(config, context) });
    },
    async generateNotes(config, context) {
      const notes = await generateNotes(config, { ...context, commits: await releaseCommits(config, context) });
      const ref = image + ':' + context.nextRelease.version;
      return ['```yaml', 'image: ' + ref, '```', '', 'Digest: `' + digest + '`', '', notes].join('\n');
    },
    prepare(_, { nextRelease }) {
      // Promote the exact tested manifest before semantic-release pushes the Git tag.
      execute('docker', ['buildx', 'imagetools', 'create', '--prefer-index=false',
        '--tag', image + ':' + nextRelease.version, '--tag', image + ':latest',
        image + '@' + digest], { stdio: 'inherit' });
    },
  };
}

export const releaseOptions = {
  branches: ['main'],
  parserOpts: {
    headerPattern: /^(\w*)(?:\((.*)\))?!?: (.*)$/,
    breakingHeaderPattern: /^(\w*)(?:\((.*)\))?!: (.*)$/,
  },
  tagFormat: 'spbf-${version}',
};
