import { tokenizePython } from "../utils/highlightPython.js";

/**
 * Renders Python source as <span class="hl-…">…</span> using the tokenizer.
 * No dangerouslySetInnerHTML — React escapes everything for us, so user
 * input like `print("</span>")` cannot break out of a token.
 */
export default function HighlightedCode({ code, startLine = 1 }) {
  const tokens = tokenizePython(code || "");
  // Split tokens by '\n' so we can render each line with its gutter.
  const splitLines = [];
  let current = [];
  for (const tok of tokens) {
    const parts = tok.text.split("\n");
    for (let i = 0; i < parts.length; i++) {
      if (parts[i].length) current.push({ type: tok.type, text: parts[i] });
      if (i < parts.length - 1) {
        splitLines.push(current);
        current = [];
      }
    }
  }
  if (current.length || splitLines.length === 0) splitLines.push(current);

  return (
    <pre className="code" tabIndex={0} aria-label="Function source code">
      <code>
        {splitLines.map((lineTokens, i) => (
          <span className="code-line" key={i}>
            <span className="ln" aria-hidden="true">
              {startLine + i}
            </span>
            {lineTokens.length === 0 ? (
              <span>{" "}</span>
            ) : (
              lineTokens.map((tok, j) => (
                <span className={`hl-${tok.type}`} key={j}>
                  {tok.text}
                </span>
              ))
            )}
            {"\n"}
          </span>
        ))}
      </code>
    </pre>
  );
}
