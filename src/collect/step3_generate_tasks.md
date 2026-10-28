## 1. `print_pulls()`

Collects closed pull requests from a GitHub repository, resolves linked issues using closing keyword patterns, and logs each enriched PR object as a line in a JSONL file.

### Input
```json
[
  "boto/boto3"
]
```

### Output
* **File Path**: `data/prs/<repo_name>-prs.jsonl` (e.g., `data/prs/boto3-prs.jsonl`)

```json
{
  "url": "https://api.github.com/repos/boto/boto3/pulls/2434",
  "id": 418255695,
  "html_url": "https://github.com/boto/boto3/pull/2434",
  "diff_url": "https://github.com/boto/boto3/pull/2434.diff",
  "number": 2434,
  "state": "closed",
  "title": "Fix dynamodb between condition parameter description",
  "body": "Fixes #1036",
  "created_at": "2020-05-14T21:27:46Z",
  "updated_at": "2020-05-15T21:51:25Z",
  "closed_at": "2020-05-15T21:51:25Z",
  "merged_at": "2020-05-15T21:51:24Z",
  "base": {
    "sha": "f877d2a71a6db42c031cc312d41a03c6ecfe7885",
    "repo": {
      "full_name": "boto/boto3"
    }
  },
  "head": {
    "sha": "3ec08847d430f59cb223a10d451a1b61cbb4ea60"
  },
  "resolved_issues": [
    "1036"
  ]
}
```

### Process
* **General**:
```mermaid
flowchart TD
    A["A. Initialize"] --> B["B. Fetch Closed PRs"]
    B --> C["C. Extract Resolved Issues"]
    C --> D["D. Append PR to .jsonl"]
    D --> E{"E. Next PR within limits?<br/>(max_pulls, cutoff_date)"}
    E -- Yes --> B
    E -- No --> F(["F. Done"])
```

* **Step B: Fetch Closed PRs**:
  1. **Fetch Data**: Calls GitHub's `GET /repos/{owner}/{repo}/pulls` endpoint with:
     * `state="closed"`: Filters for closed/merged pull requests only.
     * `sort="created"`, `direction="desc"`: Sorts newest to oldest.
     * `per_page=100`: Requests the maximum batch size allowed by GitHub API.
  2. **Handle Pages**:
     * Starts at `page = 1`.
     * Continues until either `num_pages=30` is reached (up to 3,000 PRs) or an empty page is returned.
  3. **Rate Limit Handling**:
     * Inspects remaining quota via `GET https://api.github.com/rate_limit` after every page.
     * If an `HTTP 403 Forbidden` (rate limit exceeded) occurs, sleeps for 5 minutes, then retries.
  4. **Stream Items**: Yields PR dictionary objects to Step C:
     ```json
     {
       "url": "https://api.github.com/repos/boto/boto3/pulls/2434",
       "id": 418255695,
       "html_url": "https://github.com/boto/boto3/pull/2434",
       "diff_url": "https://github.com/boto/boto3/pull/2434.diff",
       "number": 2434,
       "state": "closed",
       "title": "Fix dynamodb between condition parameter description",
       "body": "Fixes #1036",
       "created_at": "2020-05-14T21:27:46Z",
       "updated_at": "2020-05-15T21:51:25Z",
       "closed_at": "2020-05-15T21:51:25Z",
       "merged_at": "2020-05-15T21:51:24Z",
       "merge_commit_sha": "cfd7f09727b286f0b65eb46ab76ee138314e8beb",
       "head": {
         "label": "swetashre:dynamodbcondition",
         "ref": "dynamodbcondition",
         "sha": "3ec08847d430f59cb223a10d451a1b61cbb4ea60"
       },
       "base": {
         "label": "boto:develop",
         "ref": "develop",
         "sha": "f877d2a71a6db42c031cc312d41a03c6ecfe7885",
         "repo": {
           "full_name": "boto/boto3",
           "html_url": "https://github.com/boto/boto3"
         }
       }
     }
     ```

* **Step C: Extract Resolved Issues**:
  1. **Aggregate Text**: Concatenates text into a single string:
     * PR Title (`pull.title`)
     * PR Body/Description (`pull.body`)
     * Commit Messages (Fetched via GitHub's `GET /repos/{owner}/{repo}/pulls/{number}/commits`)
  2. **Clean HTML Comments**: Strips out HTML comments (`<!-- ... -->`) using `re.compile(r"(?s)<!--.*?-->")` to avoid false positives from issue/PR templates.
  3. **Regex Pattern Extraction**: Searches the combined text using the regex `re.compile(r"(\w+)\s+\#(\d+)")`. This matches word-and-number pairs like `"Fixes #1036"`.
  4. **Filter by GitHub PR Keywords**: Only retains matches where the preceding word belongs to GitHub's official resolving keywords (`PR_KEYWORDS`):
     ```json
     {"close", "closes", "closed", "fix", "fixes", "fixed", "resolve", "resolves", "resolved"}
     ```
  5. **Attach & Output Enriched PR**: Attaches the list of resolved issue ID strings to the PR object under `pull.resolved_issues`:
     ```json
     {
       "url": "https://api.github.com/repos/boto/boto3/pulls/2434",
       "id": 418255695,
       "html_url": "https://github.com/boto/boto3/pull/2434",
       "diff_url": "https://github.com/boto/boto3/pull/2434.diff",
       "number": 2434,
       "state": "closed",
       "title": "Fix dynamodb between condition parameter description",
       "body": "Fixes #1036",
       "created_at": "2020-05-14T21:27:46Z",
       "updated_at": "2020-05-15T21:51:25Z",
       "closed_at": "2020-05-15T21:51:25Z",
       "merged_at": "2020-05-15T21:51:24Z",
       "merge_commit_sha": "cfd7f09727b286f0b65eb46ab76ee138314e8beb",
       "head": {
         "label": "swetashre:dynamodbcondition",
         "ref": "dynamodbcondition",
         "sha": "3ec08847d430f59cb223a10d451a1b61cbb4ea60"
       },
       "base": {
         "label": "boto:develop",
         "ref": "develop",
         "sha": "f877d2a71a6db42c031cc312d41a03c6ecfe7885",
         "repo": {
           "full_name": "boto/boto3",
           "html_url": "https://github.com/boto/boto3"
         }
       },
       "resolved_issues": [
         "1036"
       ]
     }
     ```

### Note:
- We need to find a false positive for Section ### Process > Step C > 2

## 2. `build_dataset()`

Converts raw enriched pull requests candidate task instances by downloading git diffs, separating code fixes from test additions, fetching linked issue descriptions (`problem_statement`), and gathering issue comments made before the fix was committed (`hints_text`).

### Input
```json
{
  "url": "https://api.github.com/repos/boto/boto3/pulls/2434",
  "number": 2434,
  "merged_at": "2020-05-15T21:51:24Z",
  "diff_url": "https://github.com/boto/boto3/pull/2434.diff",
  "base": {
    "sha": "f877d2a71a6db42c031cc312d41a03c6ecfe7885",
    "repo": {
      "full_name": "boto/boto3"
    }
  },
  "resolved_issues": [
    "1036"
  ]
}
```

### Output
* **File Path**: **`data/tasks/<repo_name>-task-instances.jsonl.all`**:
```json
{
  "instance_id": "boto__boto3-2434",
  "repo": "boto/boto3",
  "pull_number": 2434,
  "base_commit": "f877d2a71a6db42c031cc312d41a03c6ecfe7885",
  "issue_numbers": [
    "1036"
  ],
  "patch": "diff --git a/boto3/dynamodb/conditions.py b/boto3/dynamodb/conditions.py\nindex 5f61f7f2e3..98a13c35d2 100644\n--- a/boto3/dynamodb/conditions.py\n+++ b/boto3/dynamodb/conditions.py\n@@ -119,8 +119,8 @@ def between(self, low_value, high_value):\n         \"\"\"Creates a condition where the attribute is greater than or equal\n         to the low value and less than or equal to the high value.\n \n-        :param low_value: The value that the attribute is greater than.\n-        :param high_value: The value that the attribute is less than.\n+        :param low_value: The value that the attribute is greater than or equal to.\n+        :param high_value: The value that the attribute is less than or equal to.\n         \"\"\"\n         return Between(self, low_value, high_value)\n \n",
  "test_patch": "",
  "problem_statement": "Documentation contradiction in the \"between\" condition\nboto3/boto3/dynamodb/conditions.py\r\n\r\n    def between(self, low_value, high_value):\r\n        \"\"\"Creates a condition where the attribute is greater than or equal\r\n        to the low value and less than or equal to the high value.\r\n        :param low_value: The value that the attribute is greater than.\r\n        :param high_value: The value that the attribute is less than.\r\n        \"\"\"\r\n\n",
  "hints_text": "Where's the contradiction at?\nThe description says: low_value <= attribute <= high_value\r\nbut the parameter description says: low_value < attribute   and  attribute < high_value",
  "created_at": "2020-05-14T21:27:46Z"
}
```
* **File Path**: **`data/tasks/<repo_name>-task-instances.jsonl`**:
````json
{
  "instance_id": "boto__boto3-1388",
  "repo": "boto/boto3",
  "pull_number": 1388,
  "base_commit": "dae5a1363b9b9e658a19b234cdbfa754b6a3f32f",
  "issue_numbers": [
    "1329"
  ],
  "patch": "diff --git a/.changes/next-release/bugfix-Filters-99196.json b/.changes/next-release/bugfix-Filters-99196.json\nnew file mode 100644\nindex 0000000000..f2762cf19e\n--- /dev/null\n+++ b/.changes/next-release/bugfix-Filters-99196.json\n@@ -0,0 +1,5 @@\n+{\n+  \"type\": \"bugfix\",\n+  \"description\": \"Fixes a bug where parameters passed to resource collections could be mutated after the collections were created.\",\n+  \"category\": \"Filters\"\n+}\ndiff --git a/boto3/resources/collection.py b/boto3/resources/collection.py\nindex 9469a355fb..083f9cdda4 100644\n--- a/boto3/resources/collection.py\n+++ b/boto3/resources/collection.py\n@@ -49,7 +49,7 @@ def __init__(self, model, parent, handler, **kwargs):\n         self._py_operation_name = xform_name(\n             model.request.operation)\n         self._handler = handler\n-        self._params = kwargs\n+        self._params = copy.deepcopy(kwargs)\n \n     def __repr__(self):\n         return '{0}({1}, {2})'.format(\n",
  "test_patch": "diff --git a/tests/functional/test_ec2.py b/tests/functional/test_ec2.py\nindex 35ca29089e..0187dc66fb 100644\n--- a/tests/functional/test_ec2.py\n+++ b/tests/functional/test_ec2.py\n@@ -34,3 +34,35 @@ def test_delete_tags(self):\n         stubber.assert_no_pending_responses()\n         self.assertEqual(response, {})\n         stubber.deactivate()\n+\n+    def test_mutating_filters(self):\n+        stubber = Stubber(self.service_resource.meta.client)\n+        instance_filters = [\n+            {'Name': 'instance-state-name', 'Values': ['running']}\n+        ]\n+        running_instances = self.service_resource.instances.filter(\n+            Filters=instance_filters\n+        )\n+\n+        # This should not impact the already-created filter.\n+        instance_filters.append(\n+            {'Name': 'instance-type', 'Values': ['c4.large']}\n+        )\n+\n+        stubber.add_response(\n+            method='describe_instances',\n+            service_response={\n+                'Reservations': []\n+            },\n+            expected_params={\n+                'Filters': [{\n+                    'Name': 'instance-state-name',\n+                    'Values': ['running']\n+                }]\n+            }\n+        )\n+\n+        with stubber:\n+            list(running_instances)\n+\n+        stubber.assert_no_pending_responses()\n",
  "problem_statement": "Chaining not working as expected\nWith Reference to document **Chainabilty** section https://boto3.readthedocs.io/en/latest/guide/collections.html \r\n\r\n```\r\nec2 = boto3.resource('ec2')\r\nfilter = [{'Name':'instance-state-name', 'Values':['running']}]\r\nrunning_instances = ec2.instances.filter(Filters=filter) \r\n\r\nfilter.append({'Name':'instance-type','Values':['c4.large']})\r\n\r\nfor instance in running_instances:\r\n  print instance.id\r\n```\r\n\r\nThe above should **NOT** filter **c4_large** instances and should print all **running** instances but it appears that it filters on **c4.large** ones too.\r\n\r\nboto3 (1.4.7)\r\nbotocore (1.7.36)\n",
  "hints_text": "I can confirm this behavior using the provided snippet of code and commenting/uncommenting the ``filter.append({'Name':'instance-type','Values':['c4.large']})``.",
  "created_at": "2017-12-12T18:13:41Z"
}
````

### Process

* **General**:
```mermaid
flowchart TD
    A["A. Read pr_file"] --> B{"B. is_valid_pull?<br/>(merged_at != null & resolved_issues > 0)"}
    B -- No --> Skip["Skip PR"]
    B -- Yes --> C["C. extract_patches()<br/>(Fetch via API)"]
    C --> D["D. extract_problem_statement_and_hints()<br/>problem_statement = issue tittle + description<br/>hints = prior comments"]
    D --> E{"E. is_valid_instance?<br/>(patch & problem_statement != empty)"}
    E -- No --> Skip
    E -- Yes --> F["F. Append to .task-instances.jsonl.all"]
    F --> G{"G. has_test_patch?<br/>(test_patch != empty)"}
    G -- Yes --> H["H. Append to .task-instances.jsonl"]
    G -- No --> Next["Next PR"]
    H --> Next
```

* **Step C: extract_patches()**:
  1. **Fetch Diff**: Downloads the PR's raw diff by requesting the `diff_url` field of the PR object:
     * **Endpoint**: `GET https://github.com/{owner}/{repo}/pull/{number}.diff` (e.g., `https://github.com/boto/boto3/pull/2434.diff`)
  2. **Response**: The body is a plain-text (`text/plain`) unified diff in git format, containing one `diff --git` section per changed file. For PR #2434:
     ```diff
     diff --git a/boto3/dynamodb/conditions.py b/boto3/dynamodb/conditions.py
     index 5f61f7f2e3..98a13c35d2 100644
     --- a/boto3/dynamodb/conditions.py
     +++ b/boto3/dynamodb/conditions.py
     @@ -119,8 +119,8 @@ def between(self, low_value, high_value):
              """Creates a condition where the attribute is greater than or equal
              to the low value and less than or equal to the high value.
     
     -        :param low_value: The value that the attribute is greater than.
     -        :param high_value: The value that the attribute is less than.
     +        :param low_value: The value that the attribute is greater than or equal to.
     +        :param high_value: The value that the attribute is less than or equal to.
              """
              return Between(self, low_value, high_value)
     ```
  3. **Split Hunks**: Parses the diff into per-file hunks with `unidiff.PatchSet`, then classifies each hunk by its file path:
     * Path contains `test`, `tests`, `e2e`, or `testing` → appended to `test_patch`.
     * Otherwise → appended to `patch` (the gold patch).
  4. **Output**: Returns `(patch, test_patch)`, which `create_instance()` stores on the task instance (consumed by Steps F and H).

* **Step D: extract_problem_statement_and_hints()**:
  1. **Resolve Linked Issues**: Iterates over `pull["resolved_issues"]`
      * ![Issue #1036 — title and body describing the contradicting docstring](../../images/boto3_issue_1036.png)
  3. **Build `problem_statement`**: Concatenates `f"{title}\n{body}\n"` for every resolved issue. For issue #1036:
      ```text
      Documentation contradiction in the "between" condition
      boto3/boto3/dynamodb/conditions.py

          def between(self, low_value, high_value):
              """Creates a condition where the attribute is greater than or equal
              to the low value and less than or equal to the high value.
              :param low_value: The value that the attribute is greater than.
              :param high_value: The value that the attribute is less than.
              """
      ```
  4. **Extract `hints_text`** (`_extract_hints()`): Keeps only information available before work on the fix started:
      * **Cutoff**: Fetches the PR's commits (`GET /repos/{owner}/{repo}/pulls/{number}/commits`) and uses the first commit's author date as the cutoff (May 15, 2020 for PR #2434).
      * **Comments**: Fetches all comments on the issue (`GET /repos/{owner}/{repo}/issues/{issue_number}/comments`) and keeps those whose `updated_at` predates the cutoff, stopping at the first later comment (comments are chronological).
      * Both comments on issue #1036 (Mar 25, 2017) predate the first commit, so both become `hints_text`, joined by `\n` (see the sample output above):
        * `"Where's the contradiction at?"` (dstufft)
        * `"The description says: low_value <= attribute <= high_value but the parameter description says: low_value < attribute and attribute < high_value"` (kfrendrich)
  5. **Output**: Returns `(problem_statement, hints_text)`, which `create_instance()` stores on the task instance (validated by Step E, persisted by Steps F and H).
