// Client-side function filter helpers.
//
// FunctionList has a search box that filters the displayed rows by function
// name, class name, or file path (substring, case-insensitive) and an
// "Only actual edits" toggle that filters by `is_ground_truth === true`.

/**
 * Filter a list of functions by free-text query and (optionally) by ground truth.
 *
 * The text query is matched as a case-insensitive substring against the
 * function name, class name, and file path. An empty/whitespace-only query
 * disables text matching. When `onlyEdits` is true, items without
 * `is_ground_truth === true` are dropped.
 *
 * @template {{id:string,name:any,class_name?:any,file?:any,is_ground_truth?:any}} T
 * @param {T[]} functions
 * @param {string} query
 * @param {{onlyEdits?:boolean}} [opts]
 * @returns {T[]}
 */
export function filterFunctions(functions, query, opts = {}) {
  if (!Array.isArray(functions)) return [];
  const q = (query ?? "").trim().toLowerCase();
  const onlyEdits = Boolean(opts?.onlyEdits);
  return functions.filter((fn) => {
    if (onlyEdits && fn?.is_ground_truth !== true) return false;
    if (!q) return true;
    const name = typeof fn?.name === "string" ? fn.name.toLowerCase() : "";
    const cls = typeof fn?.class_name === "string" ? fn.class_name.toLowerCase() : "";
    const file = typeof fn?.file === "string" ? fn.file.toLowerCase() : "";
    return name.includes(q) || cls.includes(q) || file.includes(q);
  });
}
