# Writing the mlp3ds docs

Every page on the site follows this file. Read it before you write or review a page.

## Who reads the site

The reader writes C and can already build a `.3dsx` with devkitPro. They have never trained a neural network. Teach what a network, training, and inference are, in plain words, the first time each comes up. Don't teach devkitPro setup. Link to the [devkitPro getting started guide](https://devkitpro.org/wiki/Getting_Started) instead.

mlp3ds is a library for any 3DS program. The gesture, digits, and paddle apps are examples of what the library does. Never present the library as a digit recognizer.

## The bar

Each page must beat its react.dev counterpart when a critic reads both with the names removed. Beginner pages compare against the [Learn](https://react.dev/learn) pages. API reference pages compare against the [Reference](https://react.dev/reference/react/useState) pages. The question is which page a C programmer new to neural networks would understand faster and act on sooner.

## One mode per page

Each section has one job. Don't mix them. Split and link instead.

| Section | Mode | The page does this |
|---|---|---|
| Get started | Tutorial | Walks the reader through doing one thing. Every step has a visible result, and the page says what the reader should see. |
| Technical docs, Guides | How-to | Solves one task. Assumes the reader finished Get started. Steps only, with forks where the reader has a choice. |
| Technical docs, Concepts | Explanation | Explains one topic and why it works that way. Opinion and design reasons belong here. |
| Technical docs, Examples | Explanation | Walks through how one example app uses the library, pointing at real files. |
| API reference | Reference | Describes. Dry, complete, and in the order of `include/mlp3ds.h`. |

## Page shapes

**Tutorial and how-to pages.**

1. Open with one or two sentences that say what the reader will have at the end.
2. Number the steps as `## Step 1: Build the network` when order matters.
3. Put code right after the sentence that introduces it. After the code, say what it does or what the reader should see.
4. End with one sentence that sums up what the reader can now do, then one link to the next page under `## Next steps`.

**API reference pages.** For each function, in header order:

````md
## `mlp_dense`

One sentence saying what it does.

```c
int mlp_dense(mlp_graph *g, int x, int units);
```

### Parameters

- `g`: The graph to add the layer to.
- `x`: The node the layer reads, such as an input.
- `units`: How many numbers the layer gives for each sample.

### Returns

The id of the new node, or -1 if the graph has failed.

### Caveats

- A sentence per rule, then what happens if you break it.

### Usage

A short scenario heading as `####`, one lead-in sentence, and a code block.
````

Functions that come as a pair, such as `mlp_rows` and `mlp_cols`, can share a section. The heading must still name each function in backticks, because `npm run check:api` looks for one heading per function.

## Sentences

These rules come from the pstack `unslop` and `technical-writing` skills. A critic fails a page that breaks one.

- Talk to the reader as "you", in the present tense, in active voice.
- One idea per sentence. Split sentences over about 25 words, and instructions over about 20.
- Use the plain word: "use", not "utilize" or "leverage".
- No em dashes, en dashes, or hyphens used as dashes. Use a period or a comma.
- A colon only goes before a list or an example.
- Sentence case headings.
- No "simply", "easy", "just", "quickly", or "please" in instructions.
- None of these words: additionally, crucial, delve, enhance, foster, landscape, pivotal, showcase, testament, underscore, vibrant, seamless, robust, powerful, leverage.
- No "not just X, but Y", no lists forced into threes, no closing sentence that sums up nothing.
- No metaphors or figures of speech where a literal phrase exists.
- Call each thing by one name on every page. A network is a "network", not a "model" in one place and a "net" in another. The terms below are fixed.
- Give the number, not an adjective. "0.082 ms, half a percent of a frame", not "very fast".
- Bold is for the one constraint a reader must not miss, not for terms.
- No emojis, no exclamation marks.

## Fixed terms

| Use | Not |
|---|---|
| network | model, net (except when talking about a PyTorch model) |
| graph | the `mlp_graph` object a network lives in |
| node, node id | tensor, layer handle |
| sample | example row, data point |
| input | feature vector (say "the floats you give the network") |
| weights (every number training changes, biases included) | parameters, except in API text that names `mlp_param` |
| training step | iteration |
| train, training | learn, except "the network learns" in plain explanation |
| run the network, inference | predict, evaluate |
| logits (the raw outputs before softmax) | scores |
| probabilities (the softmax outputs, which add up to 1) | scores, confidences |
| give a number (for `mlp_mse` networks) | predict a number, regression |
| sample (each recorded gesture, drawing, or rally) | example, which means the example apps |
| Old 3DS | o3DS, original 3DS |
| weight file | checkpoint, model file |

## Facts

Every number, function name, flag, and file path must be true at the commit that lands the page. Take numbers from `README.md`, `include/mlp3ds.h`, the examples, or the tests. Don't invent a number, and don't round one differently from the README. If a fact you need is not in the repo, leave it out and say so in your report.

## Code

- Code from a repo file is imported, never pasted, so the site shows what `make test` builds. Only `.mdx` pages can import. Rename a `.md` page to `.mdx` if it needs to, and the sidebar entry stays the same. `@repo` points at the repository root:

  ```mdx
  import { Code } from '@astrojs/starlight/components';
  import xor from '@repo/examples/xor.c?raw';

  <Code code={xor} lang="c" title="examples/xor.c" />
  ```

- A short fragment that only exists on the site is fine. A complete program written for the site must contain `int main` so `npm run check:snippets` compiles it.
- C blocks use the repo's style: 4-space indents, `/* */` comments.

## Links

Write internal links as absolute paths that start with the `/mlp3ds` base, such as `[Installation](/mlp3ds/get-started/installation/)`. The build fails on a relative link, on a link without the base, and on a link to a heading that does not exist. Link to repo files with full GitHub URLs, such as `https://github.com/0xPayne/mlp3ds/blob/main/examples/xor.c`.

## Checks

Run these from `docs/` before you report a page done:

```sh
npm run check:api        # every function in mlp3ds.h has a reference heading
npm run check:snippets   # every complete C program on the site compiles
npm run build            # the site builds and every internal link resolves
```
