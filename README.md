# `ogrre-split`

The `ogrre-split` package provides Google Document AI processor workflows (specifically document splitters, classifiers, and extractors) against documents stored in Google Cloud Storage (GCS) buckets.

---

## Installation

### Install from GitHub in another repository
```bash
pip install "ogrre-split @ git+https://github.com/CATALOG-Historic-Records/ogrre-split.git@main"
```

Or add the following line to your project's `requirements.txt`:
```text
ogrre-split @ git+https://github.com/CATALOG-Historic-Records/ogrre-split.git@main
```

To also install the optional PDF preprocessing dependency (`ogrre-preprocess`):
```bash
pip install "ogrre-split[preprocess] @ git+https://github.com/CATALOG-Historic-Records/ogrre-split.git@main"
```

### Local editable install (for development)
```bash
pip install -e /path/to/ogrre-split
```

---

## Importing in Python

```python
from ogrre_split import (
    GoogleDocumentProcessor,
    run_doc_processor,
    run_doc_processor_from_yaml,
)
```

For backwards compatibility, `from google_document_processor import GoogleDocumentProcessor` is also supported.

---

## Setting Up GCP Credentials JSON File

To allow `ogrre-split` to authenticate with Google Cloud services (Document AI and Google Cloud Storage), you must provide a valid GCP Service Account JSON key file (or rely on Application Default Credentials / `GOOGLE_APPLICATION_CREDENTIALS`).

1. **Obtain Service Account Key**: Download a service account JSON key file with appropriate roles (e.g., Document AI Editor/Viewer and Storage Object Admin) from the Google Cloud Console.
2. **Place in Working Directory**: Move the `.json` key file into your working directory (or pass its path to `credential_path`).
   - *Example file name*: `rloza-documentai-service-key.json` or `your-service-account-key.json`
3. **Automatic Environment Configuration**: At runtime, `GoogleDocumentProcessor` validates the `.json` file extension and automatically sets `os.environ['GOOGLE_APPLICATION_CREDENTIALS']` to point to the designated key file.

---

## Adding the Name to the Input YAML File

Configuration for running the document processor is controlled via a YAML file (default: `inputs_google_document_processor.yaml`).

1. Open `inputs_google_document_processor.yaml` (or your custom YAML input file) in your working directory.
2. Under the `general_info` section, update the `credential_path` key to match the filename of your GCP credentials JSON file:

```yaml
general_info:
    # Project Number (found under Dashboard > Project number in GCP Console)
    project_id: 1095146523031
    # Location for the Document AI API ('us' or 'eu')
    location: 'us'
    # Path or filename of the credentials JSON file
    credential_path: 'your-service-account-key.json'
```

3. Ensure other relevant YAML sections are properly configured:
   - **`bucket_info`**:
     - `bucket_name`: Name of the Google Cloud Storage bucket containing the input document directories.
     - `group_names`: List of document group subdirectories to process.
   - **`processor_info`**:
     - `processor_name`: Logical name for the processor run.
     - `processor_id`: GCP Document AI Processor ID.
     - `processor_version_id`: Version ID of the Document AI processor.
     - `processor_type`: Set to `'splitter'` (or classifier/extractor).
     - `processor_labels`: List of string labels defined by the Document AI splitter.
   - **`run_options`**:
     - `run_processors`: `True` or `False` (controls Document AI batch processing).
     - `split_documents`: `True` or `False` (controls actual PDF document splitting).

---

## Commands for Running the Splitter

Once installed, you can run the CLI via `ogrre-split`, `python -m ogrre_split`, or directly via `python google_document_processor.py` from the `ogrre-split` repository directory.

### 1. Default Run (Using `inputs_google_document_processor.yaml`)
Run the script using the default configuration settings:
```bash
ogrre-split
# or:
python -m ogrre_split
# or:
python google_document_processor.py
```

### 2. Specifying a Custom Input YAML File
Use the `--file` flag to specify a custom YAML configuration file:
```bash
ogrre-split --file inputs_google_document_processor.yaml
```
See `inputs_google_document_processor.yaml` for details on configurable settings.

### 3. Execution Control Command Options

The splitter workflow consists of two main stages:
1. **Processor Execution (`--run_processors`)**: Sends documents to Google Document AI to generate JSON split instructions.
2. **Document Splitting (`--split_documents`)**: Uses generated JSON split instructions to physically split the PDF files.

#### Step 1: Generate Split Instructions Only
Run Document AI processors without performing physical PDF splitting:
```bash
python google_document_processor.py --file inputs_google_document_processor.yaml --run_processors True --split_documents False
```

#### Step 2: Perform PDF Document Splitting Only
Split PDF documents using previously generated JSON instructions:
```bash
python google_document_processor.py --file inputs_google_document_processor.yaml --run_processors False --split_documents True
```

#### Run Both Stages Sequentially
Generate split instructions and split the documents in a single execution run:
```bash
python google_document_processor.py --file inputs_google_document_processor.yaml --run_processors True --split_documents True
```
