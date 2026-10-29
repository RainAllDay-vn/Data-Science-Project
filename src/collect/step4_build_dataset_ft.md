## 1. `build_dataset_ft()`

Combines all repository-level candidate task instances (`*-task-instances.jsonl.all`) from `data/tasks/` into a single consolidated dataset (`SWE_PRS_FT_DATASET.jsonl`). It shuffles instances per repository and removes the `test_patch` field.

### Input
* **Source Files**:
  * Scans for all files matching `data/tasks/*-task-instances.jsonl.all`.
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

### Output
* **File Path**: `data/datasets/SWE_PRS_FT_DATASET.jsonl`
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
  "problem_statement": "Documentation contradiction in the \"between\" condition\nboto3/boto3/dynamodb/conditions.py\r\n\r\n    def between(self, low_value, high_value):\r\n        \"\"\"Creates a condition where the attribute is greater than or equal\r\n        to the low value and less than or equal to the high value.\r\n        :param low_value: The value that the attribute is greater than.\r\n        :param high_value: The value that the attribute is less than.\r\n        \"\"\"\r\n\n",
  "hints_text": "Where's the contradiction at?\nThe description says: low_value <= attribute <= high_value\r\nbut the parameter description says: low_value < attribute   and  attribute < high_value",
  "created_at": "2020-05-14T21:27:46Z"
}
```

### Process

* **General**:
```mermaid
flowchart TD
    B["For each repository task file"] --> C["Shuffle"]
    C --> D["Delete test_patch key"]
    D --> E["Append to SWE_PRS_FT_DATASET.jsonl"]
    E --> F{"More repo task files?"}
    F -- Yes --> B
    F -- No --> G(["Done"])
```
