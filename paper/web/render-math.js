// Reads [{tex, display}] as JSON on stdin and prints the rendered HTML strings as JSON.
// The macros come from the LaTeX preamble (argument 1, a JSON object).
const katex = require('katex');
const macros = JSON.parse(process.argv[2] || '{}');
let input = '';
process.stdin.on('data', d => (input += d));
process.stdin.on('end', () => {
  const items = JSON.parse(input);
  const out = items.map(({ tex, display }) =>
    katex.renderToString(tex, { displayMode: display, throwOnError: true, macros: { ...macros }, strict: 'ignore', trust: true, output: 'html' })
  );
  process.stdout.write(JSON.stringify(out));
});
