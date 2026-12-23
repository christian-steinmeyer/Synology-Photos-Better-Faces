import semanticRelease from 'semantic-release';
import { imagePlugin, releaseOptions } from './release.mjs';

const { IMAGE, DIGEST } = process.env;
if (!IMAGE || !/^sha256:[a-f0-9]{64}$/.test(DIGEST)) throw new Error('Missing image or digest');

await semanticRelease({
  ...releaseOptions,
  plugins: [
    imagePlugin(IMAGE, DIGEST),
    ['@semantic-release/github', {
      successCommentCondition: false, failCommentCondition: false, releasedLabels: false,
    }],
  ],
});
