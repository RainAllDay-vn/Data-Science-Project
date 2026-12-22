import { useState } from "react";
import { CheckIcon, CopyIcon } from "./Icons.jsx";

/**
 * Copy-to-clipboard hook: tracks the transient "copied" state used to swap
 * the button icon for a check mark.
 */
export function useCopy(text) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard can be blocked (e.g. not on localhost/https); nothing else to do
    }
  }
  return { copied, copy };
}

/**
 * Small icon button that copies `value` to the clipboard.
 * Shared by PrSummary (PR URL) and FunctionItem (function id).
 */
export default function CopyButton({ value, label }) {
  const { copied, copy } = useCopy(value);
  return (
    <button
      type="button"
      className="btn-icon"
      onClick={copy}
      title={copied ? "Copied" : `Copy ${label}`}
      aria-label={copied ? `${label} copied` : `Copy ${label}`}
      disabled={!value}
    >
      {copied ? <CheckIcon size={15} /> : <CopyIcon size={15} />}
    </button>
  );
}
