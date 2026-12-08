"""
Module containing GoogleDocumentProcessor class, which is used to make a
batch processing requests to Google Document AI.
"""

import os
import argparse
import re
import json
import yaml
from pathlib import Path
from typing import Optional
import logging
from datetime import datetime
from collections import defaultdict
from io import BytesIO
from pypdf import PdfReader, PdfWriter
from tqdm import tqdm
import gc  # For garbage collection

from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import InternalServerError
from google.api_core.exceptions import RetryError
from google.cloud import documentai
from google.cloud import storage
from google.cloud.documentai_v1.types.document import Document

# Name of the output directory created in the directory containing this file
OUTPUT_DIRECTORY = 'output'

DEFAULT_MAX_BATCH_SIZE = 5000

ACCEPTABLE_LOCATIONS = ['us', 'eu']

# Currently, only .pdf files work with split_documents().
ACCEPTABLE_FILE_EXTENSIONS = ['.pdf', '.tif', '.jpeg', '.png', '.gif']

# Keys are the file extensions, values corresponds with the mime_type given for google.cloud.documentai.GcsDocument().
# The file_extension given is used to select the appropriate mime_type.
INPUT_MIME_TYPES = {'.pdf': 'application/pdf',
                    '.tif': 'image/tif',
                    '.jpeg': 'image/jpeg',
                    '.png': 'image/png',
                    '.gif': 'image/gif'}

SPLITTER_PROCESSOR_TYPES = ['splitter', 'ca-splitter', 'NEWTS_Splitter V1', 'NEWTS_Simple_Splitter']

CLASSIFIER_PROCESSOR_TYPES = ['classifier', 'completion-classifier', 'plugging-classifier']

EXTRACTOR_PROCESSOR_TYPES = ['extractor']

# File types expected for the credentials file - can add more file types
CREDENTIAL_FILE_EXTENSIONS = ['.json']

PROCESSING_STATS_FILE_NAME = 'split_processing_stats'

# Directory names used for the Google bucket files
BUCKET_INPUT_DIR_RUN_PROC_RAW = 'Original Documents'
BUCKET_INPUT_DIR_RUN_PROC_PREP = 'Preprocessed Documents'
BUCKET_INPUT_DIR_SPLIT_DOCS = 'Split Documents'

BUCKET_OUTPUT_DIR_RUN_PROC = 'Processor Outputs'
BUCKET_OUTPUT_DIR_SPLIT_DOCS = 'Split Documents'

# Structure of the keys in the input .yaml files used for the function run_doc_processor_from_yaml().
INPUT_DICT_STRUCT = {
    'general_info': {key: None for key in [
        'project_id', 'location', 'credential_path']},
    'bucket_info': {key: None for key in [
        'bucket_name', 'group_names', 'bucket_output_dir']},
    'processor_info': {key: None for key in [
        'processor_name', 'processor_id', 'processor_version_id', 'processor_labels',
        'processor_type', 'prev_processor_name', 'label_from_prev_processor']},
    'run_options': {key: None for key in [
        'run_preprocessing', 'run_processors', 'split_documents', 'use_preprocessed_docs', 'files_to_run', 'files_to_skip',
        'require_explicit_files', 'update_files_to_skip_by_local', 'update_files_to_skip_by_cloud', 'file_extension', 'max_batch_size',
        'field_mask']},
}

# Keyword arguments for the example functions. Default values defined here to ensure consistency between the different
# functions.
DEFAULT_KW_ARG_VALS = {
    'yaml_filename': 'inputs_google_document_processor.yaml',
    'run_preprocessing': False,
    'run_processors': True,
    'split_documents': False,
}

# Number of seconds used for the timeout argument in operation.result() during the method change_processor_deployment().
MAX_TIMEOUT_SECONDS = 1800

class GoogleDocumentProcessor():
    """
    The GoogleDocumentProcessor class is used run Google DocumentAI processors (splitter, classifiers, or extractors) on sets of
    documents (large or small sets). It takes documents from Google Cloud Buckets and writes output files to the buckets.
    The files produced by the method batch_process_documents_with_auto_batching() specify how documents can be manipulated
    (split the documents into different sections, classify the different types for each section, and extract the sections
    from the documents). After those files have been produced by the GoogleDocumentProcessor class, the BatchSplitter class can
    use the instructions from those files to manipulate the documents.
    """
    def __init__(self, name, credential_path, project_id, bucket_name, processor_name,
                 processor_id, processor_version_id, group_name, processor_type='splitter', file_extension='.pdf',
                 location='us', use_preprocessed_docs=False, max_batch_size=None, class_type=None,
                 local_out_dir=None, prev_processor_name=None, label_from_prev_processor=None, files_to_run=None,
                 files_to_skip=None, require_explicit_files=False, update_files_to_skip_by_local=True,
                 update_files_to_skip_by_cloud=True, field_mask=None, raise_err_for_page_refs=False, log_text=False,
                 processor_labels=None, log_level='Debug', add_done_callback=False, log_extra_run_messages=True,
                 configure_root_logger=True):
        """Initializes the GoogleDocumentProcessor class.

        Method to initialize the GoogleDocumentProcessor class.

        Many of the arguments require information about the Google Cloud project, Google Cloud Buckets, or specific
        processors. The descriptions of these arguments refer to the welcome page for the Google Cloud project - that
        welcome page will have a URL in the format https://console.cloud.google.com/welcome?project=..., where ...
        is replaced with the project name.

        Args:
            name (str): name of the GoogleDocumentProcessor object created.
            credential_path (str): Path to the .json service account key file. This file provides the permissions required
                to access the Google Cloud services used by the GoogleDocumentProcessor class.
            project_id (str): identification number for the Google Cloud project. Found by going to the welcome page for
                the Google Cloud project and clicking on "Dashboard" - the number shown under "Project number" should
                be used for this argument. There is also a "Project ID" shown - do not use that value for this variable.
            bucket_name (str): Name of the Google Cloud Bucket containing the input documents and output locations. The
                input and output locations will be subfolders of the Google bucket directory f'gs://{bucket_name}/...'.
                The bucket_name is meant to correspond with the organization providing the documents.
            processor_name (str): name of the processor being used. Used for output folder names (in ) and in logged messages.
            processor_id (str): identification number for processor. Found by going to the welcome page for the project,
                using the search bar to search for "document ai," selecting the "Document AI" page, going to "My
                processors" (on the left), and choosing the processor from the list. The next page shows the processor
                ID under "Basic information."
            processor_version_id (str): version number for the processor. Found by going to the welcome page for the project,
                using the search bar to search for "document ai," selecting the "Document AI" page, going to "My
                processors" (on the left), choosing the processor from the list, and then clicking "Deploy & use" on
                the left. The version ID is shown on the following page.
            group_name (str): Name of the document group being assessed. Only used for logged messages.

        Keyword Args:
            processor_type (str): The type of processor being used. Can be given as "splitter", "classifier", or
                "extractor". Alternatively, can be given as one of the strings in the global variables
                SPLITTER_PROCESSOR_TYPES, CLASSIFIER_PROCESSOR_TYPES, or EXTRACTOR_PROCESSOR_TYPES (e.g., instead of
                the general 'classifier' type, more specific designations of 'completion-classifier' and
                'plugging-classifier' were made for well completion and well plugging reports).
            file_extension (str): File extension for the documents being processed. Default value is '.pdf'.
            location (str): Used to generate the api_endpoint for google.api_core.client_options.ClientOptions(). Can
                be given as 'us' or 'eu'.
            use_preprocessed_docs (bool): If the input documents have not been split yet, specifies if the documents
                are the original, unmodified files (False) or if the documents have been preprocessed (True). Such
                preprocessing can include turning a vector image into a rasterized image, rotating the image to allow
                for horizontal text (helps with text extraction), and adjustments to image contrast. This keyword
                argument impacts how bucket_input_dir is set if bucket_input_dir is given as None.
            max_batch_size (int): If the number of documents being handled during the method
                batch_process_documents_with_auto_batching() is less than this value, they will all be processed in a
                single batch. Otherwise, the documents are processed in multiple batches of this size.
            class_type (str): Name of the class of this object, 'GoogleDocumentProcessor'. Included as an argument so it
                can be modified by other classes inheriting from the GoogleDocumentProcessor class.
            local_out_dir (str): The local directory that will contain the logging file created by the method
                set_up_logging_file() and the .json files created by the method run_batch_process_documents(). The
                directory name provided will be placed in the "output" folder in the location of the GoogleDocumentProcessor
                class file.
            prev_processor_name (str): If the current processor is splitting the results from another processor, this
                keyword argument is given as the name of the other processor. If the current processor is splitting
                original documents (documents that have not been split yet), then this value is given as None.
            files_to_run (list): A list of specific files to run - no other files will be assessed. Useful for cases
                where specific files need to be rerun. For example, if one file had an error due to the page limit, that
                file could be split into two parts and reuploaded to the Google bucket. Then, to run the two new files,
                the files_to_run keyword argument could be given as a list containing the names of the two new files.
                The files specified should be present in the gcs_input_prefix directory (defined below). The file should
                be specified with the name and extension (not the full pathway within the Google bucket). If this list
                is given, then the files_to_skip keyword argument will have no impact. If given as None, all files in
                the gcs_input_prefix directory will be run (unless files_to_skip is given or automatically updated).
            files_to_skip (list): A list of specific files to exclude during the run. The files specified should be
                present in the gcs_input_prefix directory (defined below). The file names should include the extension,
                but not the full pathway. If given as None and files_to_run is None, all files in the gcs_input_prefix
                directory will be run. If files_to_run is given as a list, then files_to_skip will have no impact.
            require_explicit_files (bool): If True, requires files_to_run to be provided as a non-empty list of
                filenames. Prevents accidentally processing or splitting all files in the GCS bucket when files_to_run
                is None or empty.
            update_files_to_skip_by_local (bool): Specifies if the files_to_skip attribute should automatically be updated
                to include the names of files with .json files saved to the local_out_dir.
            update_files_to_skip_by_cloud (bool): Specifies if the files_to_skip attribute should automatically be updated
                to include the names of files in the Google bucket used for output (set with this combination of arguments
                and keyword arguments: f'{bucket_output_dir}/{group_name}/{processor_name}').
            field_mask (str): Specifies which fields to include in the output documents. For example, it can be given as
                'text,entities,pages.pageNumber'. Used in google.cloud.documentai.DocumentOutputConfig.GcsOutputConfig().
            raise_err_for_page_refs (bool): Specifies whether to raise an error during format_splitter_results() when
                an entity (from the entities attribute of the document object returned by documentai.Document.from_json())
                has more than two page references.
            log_text (bool): Specifies if the GoogleDocumentProcessor should log the text of each document during the method
                run_batch_process_documents().
            processor_labels (list): List of known document types created through document splitting. This
                attribute is required for the method check_for_duplicates(), which is run during split_documents().
            log_level (str): Logging level used for messages produced by the GoogleDocumentProcessor object. Can be given
                as 'All', 'Debug', 'Info', 'Warning', 'Error', or 'Critical' (with fewer messages logged going from
                'All' to 'Critical').
            add_done_callback (bool): Specifies whether the add_done_callback() method of the
                google.cloud.documentai.DocumentProcessorServiceClient class should be called during the method
                run_batch_process_documents().
            log_extra_run_messages (bool): Specifies whether to log extra messages at the beginning of the methods
                batch_process_documents_with_auto_batching() and run_batch_process_documents(). Can be useful when
                debugging issues.

        Returns:
            class_obj (GoogleDocumentProcessor): :class:`GoogleDocumentProcessor` object
        """
        # Allowing flexibility with class_type, in case future classes inherit from GoogleDocumentProcessor
        if class_type is None or not isinstance(class_type, str):
            if class_type is not None and not isinstance(class_type, str):
                err_msg = ''.join([
                    f'The class_type provided was not a string (type: {type(class_type)}). The class_type will ',
                    'be automatically changed to GoogleDocumentProcessor.'])
                logging.error(err_msg)

            class_type = 'GoogleDocumentProcessor'

        self.class_type = class_type

        if not isinstance(name, str):
            err_msg = ''.join([
                f'For the {self.class_type} object created, the name provided was not a string (type: {type(name)}). ',
                f'The name will be automatically changed to {self.class_type + "1"}.'])
            logging.error(err_msg)

            name = class_type + '1'

        self.name = name

        self.msg_start = f'For the {self.class_type} {self.name},'

        self.orig_dir = os.getcwd()

        # Names and input values for the keyword arguments
        kw_arg_inputs = {
            'local_out_dir': local_out_dir,
            'file_extension': file_extension,
            'location': location,
            'use_preprocessed_docs': use_preprocessed_docs,
            'max_batch_size': max_batch_size,
            'project_id': project_id,
            'bucket_name': bucket_name,
            'processor_name': processor_name,
            'processor_type': processor_type,
            'processor_id': processor_id,
            'processor_version_id': processor_version_id,
            'group_name': group_name,
            'credential_path': credential_path,
            'prev_processor_name': prev_processor_name,
            'label_from_prev_processor': label_from_prev_processor,
            'files_to_run': files_to_run,
            'files_to_skip': files_to_skip,
            'require_explicit_files': require_explicit_files,
            'update_files_to_skip_by_local': update_files_to_skip_by_local,
            'update_files_to_skip_by_cloud': update_files_to_skip_by_cloud,
            'field_mask': field_mask,
            'raise_err_for_page_refs': raise_err_for_page_refs,
            'log_text': log_text,
            'processor_labels': processor_labels,
            'add_done_callback': add_done_callback,
            'log_extra_run_messages': log_extra_run_messages,
            'configure_root_logger': configure_root_logger,
        }

        # Names of the keyword arguments, with the variable type required for the related attribute
        attr_types = {
            'local_out_dir': str,
            'file_extension': str,
            'location': str,
            'use_preprocessed_docs': bool,
            'max_batch_size': int,
            'project_id': str,
            'bucket_name': str,
            'processor_name': str,
            'processor_type': str,
            'processor_id': str,
            'processor_version_id': str,
            'group_name': str,
            'credential_path': str,
            'prev_processor_name': str,
            'label_from_prev_processor': str,
            'files_to_run': list,
            'files_to_skip': list,
            'require_explicit_files': bool,
            'update_files_to_skip_by_local': bool,
            'update_files_to_skip_by_cloud': bool,
            'field_mask': str,
            'raise_err_for_page_refs': bool,
            'log_text': bool,
            'processor_labels': list,
            'add_done_callback': bool,
            'log_extra_run_messages': bool,
            'configure_root_logger': bool,
        }

        local_out_dir_def = os.path.join(self.orig_dir, OUTPUT_DIRECTORY)
        if isinstance(processor_name, str):
            local_out_dir_def = os.path.join(local_out_dir_def, processor_name)

        if isinstance(group_name, str):
            local_out_dir_def = os.path.join(local_out_dir_def, group_name)

        attr_defaults = {
            'local_out_dir': local_out_dir_def,
            'file_extension': '.pdf',
            'location': ACCEPTABLE_LOCATIONS[0],
            'use_preprocessed_docs': False,
            'max_batch_size': DEFAULT_MAX_BATCH_SIZE,
            'project_id': '',
            'bucket_name': '',
            'processor_name': 'PROCESSOR_NAME',
            'processor_type': '',
            'processor_id': '',
            'processor_version_id': '',
            'group_name': None,
            'credential_path': '',
            'prev_processor_name': None,
            'label_from_prev_processor': None,
            'files_to_run': None,
            'files_to_skip': None,
            'require_explicit_files': False,
            'update_files_to_skip_by_local': True,
            'update_files_to_skip_by_cloud': True,
            'field_mask': None,
            'raise_err_for_page_refs': False,
            'log_text': False,
            'processor_labels': None,
            'add_done_callback': False,
            'log_extra_run_messages': False,
            'configure_root_logger': True,
        }

        kw_arg_must_exist = ['local_out_dir', 'credential_path']

        kw_arg_dirs = ['local_out_dir']

        # These attributes must have one of the expected values
        options_for_kw_args = {
            'file_extension': ACCEPTABLE_FILE_EXTENSIONS,
            'location': ACCEPTABLE_LOCATIONS,
        }

        # These attributes can be stored as None values
        kw_args_none_vals = [
            'group_name', 'prev_processor_name', 'label_from_prev_processor', 'files_to_run', 'files_to_skip',
            'field_mask', 'processor_labels', 'credential_path',
        ]

        # These keyword arguments must be given as strings, extra error messages are logged if they are not
        kw_args_str_required = [
            'project_id', 'processor_type', 'processor_id', 'processor_version_id',
        ]

        for kw_arg_name, kw_arg_val in kw_arg_inputs.items():
            if kw_arg_name not in attr_types.keys() or kw_arg_name not in attr_defaults.keys():
                err_msg = ''.join([
                    f'{self.msg_start} the keyword argument {kw_arg_name} was not one of the keys of the ',
                    'attr_types dictionary. Adjust the init method as necessary.'])
                logging.error(err_msg)

            else:
                if kw_arg_val is None:
                    warning_msg = ''.join([
                        f'{self.msg_start} the {kw_arg_name} was provided as None. The default of {attr_defaults[kw_arg_name]} ',
                        f'will be used.'])
                    logging.warning(warning_msg)

                    kw_arg_val = attr_defaults[kw_arg_name]

                elif kw_arg_name not in kw_args_none_vals:
                    try:
                        kw_arg_val = attr_types[kw_arg_name](kw_arg_val)
                    except Exception as e:
                        err_msg_addition = ''
                        if kw_arg_name in kw_args_str_required:
                            err_msg_addition = ''.join([
                                f'A valid {kw_arg_name} value is required for the {self.class_type} object. It will be ',
                                f'set to {attr_defaults[kw_arg_name]} - change the value before attempting to use the ',
                                'object. '])

                        err_msg = ''.join([
                            f'{self.msg_start} the {kw_arg_name} provided was not of the required type ',
                            f'({attr_types[kw_arg_name]}). The default of {attr_defaults[kw_arg_name]} will be used. ',
                            f'{err_msg_addition}Error message from the attempt to convert {kw_arg_name}: \n{e}'])
                        logging.error(err_msg)

                        kw_arg_val = attr_defaults[kw_arg_name]

                if kw_arg_name in options_for_kw_args.keys():
                    if kw_arg_val is None:
                        kw_arg_val = attr_defaults[kw_arg_name]

                    elif kw_arg_val not in options_for_kw_args[kw_arg_name]:
                        err_msg = ''.join([
                            f'{self.msg_start} the {kw_arg_name} provided ("{kw_arg_val}") was not one of the acceptable values ',
                            f'({options_for_kw_args[kw_arg_name]}). Using the default value of {attr_defaults[kw_arg_name]}.'])
                        logging.error(err_msg)

                if kw_arg_name in kw_arg_must_exist and not (kw_arg_name == 'credential_path' and not kw_arg_val):
                    if not os.path.exists(kw_arg_val):
                        attr_type = 'directory' if kw_arg_name in kw_arg_dirs else 'file'

                        # Check if it was given relative to self.orig_dir and the default output directory
                        adjusted_path = os.path.join(self.orig_dir, OUTPUT_DIRECTORY, kw_arg_val)

                        if os.path.exists(adjusted_path):
                            kw_arg_val = adjusted_path

                        elif not os.path.exists(adjusted_path):
                            partial_msg = ''.join([
                                f'{self.msg_start} the {kw_arg_name} provided ({kw_arg_val}) did not lead to an existing ',
                                f'{attr_type}. Adjusting the path based on the directory of the {self.class_type} class ',
                                f'file ({adjusted_path}) also did not lead to an existing {attr_type}. '])

                            if attr_type == 'file':
                                err_msg = partial_msg + ''.join([
                                    f'It will be set to {attr_defaults[kw_arg_name]}, and the value should be changed. ',
                                    f'A valid {kw_arg_name} is required for the {self.class_type} object to work.'])
                                logging.error(err_msg)

                                kw_arg_val = attr_defaults[kw_arg_name]

                            elif attr_type == 'directory':
                                warning_msg = partial_msg + ''.join([
                                    f'The {self.class_type} object {self.name} will attempt to create the directory.'])
                                logging.warning(warning_msg)

                        if not os.path.exists(adjusted_path) and attr_type == 'directory':
                            dir_created = False
                            try:
                                os.makedirs(adjusted_path, exist_ok=True)
                                kw_arg_val = adjusted_path
                                dir_created = True
                            except:
                                try:
                                    os.makedirs(kw_arg_val, exist_ok=True)
                                    dir_created = True
                                except Exception as e:
                                    err_msg = ''.join([
                                        f'{self.msg_start} the {kw_arg_name} provided is meant to represent a directory. ',
                                        f'The directory given ({kw_arg_val}) could not be created. It also could not be ',
                                        f'created after being adjusted to use the starting directory of the {self.class_type} ',
                                        f'file ({adjusted_path}). It will be set to the default of {attr_defaults[kw_arg_name]}.',
                                        f'Error message from the attempt to create the {kw_arg_name} directory: \n{e}'])
                                    logging.error(err_msg)
                                    kw_arg_val = attr_defaults[kw_arg_name]

                            info_msg_partial = f'The {self.class_type} object {self.name} '
                            info_msg_addition = 'created' if dir_created else 'did not succeed in creating'
                            info_msg = info_msg_partial + info_msg_addition + f' the directory {kw_arg_val}'

                            logging.info(info_msg)

                setattr(self, kw_arg_name, kw_arg_val)

        if self.configure_root_logger:
            try:
                # Logged messages prior to this point will not be saved to the file, but the steps above
                # help to ensure that the local_out_dir is valid.
                _ = self.set_up_logging_file(self.local_out_dir, log_level)
            except Exception as e:
                err_msg = ''.join([
                    f'{self.msg_start} an error occurred during the method set_up_logging_file(). The log file will not be ',
                    f'saved until that method runs successfully. Error message from the attempt: \n{e}'])
                logging.error(err_msg)

        try:
            _ = self.set_credentials()
        except Exception as e:
            err_msg = ''.join([
                f'{self.msg_start} an error occurred during the method set_credentials(). The GoogleDocumentProcessor ',
                'object will not have full functionality (i.e., the run_batch_process_documents() method) until the ',
                'self.credential_path attribute has been set to a valid file pathway. Error message from the ',
                f'attempt: \n{e}'])
            logging.error(err_msg)

        # Used for google.cloud.documentai.GcsDocument() in run_batch_process_documents().
        self.input_mime_type = INPUT_MIME_TYPES.get(self.file_extension, list(INPUT_MIME_TYPES.keys())[0])

        # Placeholders for bucket_input_dir, bucket_output_dir, gcs_input_prefix, and gcs_output_uri. Automatically
        # changed during batch_process_documents_with_auto_batching() and split_documents(). Note that gcs_input_prefix
        # and gcs_output_uri are only used during batch_process_documents_with_auto_batching()).
        self.bucket_input_dir = self.bucket_output_dir = self.gcs_input_prefix = self.gcs_output_uri = None

    def set_credentials(self):
        """Checks the credentials file self.credential_path - if it is one of the correct file files, sets the file using os.environ['GOOGLE_APPLICATION_CREDENTIALS'].

        Method that checks if the self.credential_path attribute is the path to a valid service account key
        file. If the file is one of the acceptable file types, it is set using os.environ['GOOGLE_APPLICATION_CREDENTIALS'].

        Returns:
            credentials_found (bool): Specifies if a valid credentials file type was found using the
                self.credentials_path attribute.
        """
        if not self.credential_path:
            logging.info(
                f'{self.msg_start} no credential_path was provided; using Application Default Credentials '
                'or existing GOOGLE_APPLICATION_CREDENTIALS environment configuration.'
            )
            return True

        credentials_found = ext_found = False

        for extension in CREDENTIAL_FILE_EXTENSIONS:
            if self.credential_path.endswith(extension):
                ext_found = True

        if not ext_found:
            err_msg = ''.join([
                f'{self.msg_start} credential_path provided ({self.credential_path}) did not use one of the ',
                f'file extensions expected for a credentials file ({CREDENTIAL_FILE_EXTENSIONS}). The value provided ',
                'may not work - check your credentials file.'])
            logging.error(err_msg)
        else:
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = self.credential_path
            credentials_found = True

        return credentials_found

    @staticmethod
    def set_up_logging_file(logging_file_dir, log_level, logging_file_name=None, default_log_level='Debug'):
        """Sets up the logging file.

        Method that sets up the logging file used by the GoogleDocumentProcessor object.

        Args:
            logging_file_dir (str): path to the directory where the logging file will be saved.
            log_level (str): logging level to use - 'All', 'Debug', 'Info', 'Warning',
                'Error', or 'Critical'

        Keyword Args:
            logging_file_name (str): name of the logging file
            default_log_level (str): If the log_level provided is not an acceptable
                value, it will automatically be set to default_log_level.

        Returns:
            log_file_path (str): path to the log file
        """
        if logging_file_name is None:
            start_time = datetime.now()
            now = start_time.strftime('%Y-%m-%d_%H.%M.%S')
            logging_file_name = f'results_log_{now}.log'

        log_dict = {'All': logging.NOTSET,
                    'Debug': logging.DEBUG,
                    'Info': logging.INFO,
                    'Warning': logging.WARNING,
                    'Error': logging.ERROR,
                    'Critical': logging.CRITICAL}

        if log_level in log_dict:
            log_level = log_dict[log_level]
        else:
            warning_msg = ''.join([
                f'The logging level was specified as {log_level}, but this input ',
                'did not match one of the expected values ({list(log_dict.keys())}). ',
                f'The logging level will be set to {default_log_level}.'])
            logging.warning(warning_msg)

            log_level = log_dict[default_log_level]

        # .log file containing messages
        log_file_path = os.path.join(logging_file_dir, logging_file_name)

        logger = logging.getLogger('')

        # Remove default existing handlers
        logger.handlers.clear()
        logger.setLevel(log_level)

        # logging formatter for log files with more details
        log_formatter1 = logging.Formatter(
            fmt='%(levelname)s %(module)s.%(funcName)s: %(message)s',
            datefmt='%m-%d %H:%M')

        # logging formatter for console output
        log_formatter2 = logging.Formatter(
            fmt='%(levelname)-8s %(message)s',
            datefmt='%m-%d %H:%M')

        # Setup logging to log file
        file_handler = logging.FileHandler(filename=log_file_path, mode='w')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(log_formatter1)
        logger.addHandler(file_handler)

        # Setup logging to console
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(log_formatter2)
        logger.addHandler(console)

        return log_file_path

    def get_client(self):
        """Returns the client from google.cloud.documentai.DocumentProcessorServiceClient

        Method that returns the client using DocumentProcessorServiceClient.

        Returns:
            client (google.cloud.documentai.DocumentProcessorServiceClient)
        """
        client = None

        try:
            # You must set the `api_endpoint` if you use a location other than "us".
            opts = ClientOptions(api_endpoint=f"{self.location}-documentai.googleapis.com")

            client = documentai.DocumentProcessorServiceClient(client_options=opts)
        except Exception as e:
            err_msg = f"{self.msg_start} there was an error during the method get_client(). Error message: {e}"
            logging.error(err_msg)

        return client

    def change_processor_deployment(self, deploy=True):
        """Deploys or undeplots the processor being used.

        Method that attempts to deploy or undeploy the processor being used.

        Keyword Args:
            deploy (bool): Specifies if the method should attempt to deploy (True) or undeploy (False) the processor
                being used.

        Returns:
            success (bool): Specifies if the deployment status of the processor was successfully changed (True) or not
                (False). If the processor already had the requested deployment status, this value is returned as True.
        """
        if self.log_extra_run_messages:
            logging.info(f"{self.msg_start} beginning the method change_processor_deployment() for the processor {self.processor_name} .")

        deployment_modifier = '' if deploy else 'un'

        deployment_action = f'{deployment_modifier}deployment'
        deployment_action_present = f'{deployment_modifier}deploy'
        deployment_action_past = f'{deployment_modifier}deployed'

        success = False

        client = self.get_client()

        if client is not None:
            already_set = False
            try:
                parent = client.processor_path(self.project_id, self.location, self.processor_id)
                processor_versions = client.list_processor_versions(parent=parent)

                processor_state = None
                for processor_version in processor_versions:
                    processor_version_id = client.parse_processor_version_path(
                        processor_version.name)["processor_version"]

                    if processor_version_id == self.processor_version_id:
                        processor_state = processor_version.state

                if deploy and processor_state == documentai.ProcessorVersion.State.DEPLOYED:
                    already_set = True
                elif not deploy and processor_state == documentai.ProcessorVersion.State.UNDEPLOYED:
                    already_set = True

                if already_set:
                    logging.info(f"{self.msg_start} processor {self.processor_name} was already {deployment_action_past}.")
                    success = True

            except Exception as e:
                err_msg = ''.join([
                    f"{self.msg_start} there was an error while attempting to check the deployment status of the ",
                    f"processor {self.processor_name}. Error message: {e}"])
                logging.error(err_msg)

            if not already_set:
                name = None
                try:
                    # Build the full resource path for the processor version
                    name = client.processor_version_path(self.project_id, self.location, self.processor_id, self.processor_version_id)
                except Exception as e:
                    err_msg = ''.join([
                        f"{self.msg_start} there was an error while during the method change_processor_deployment(), ",
                        f"while attempting to use processor_version_path() for the processor {self.processor_name}. ",
                        f"Error message: {e}"])
                    logging.error(err_msg)

                if name is not None:
                    try:
                        # Request deployment or undeployment of the specified version
                        if deploy:
                            operation = client.deploy_processor_version(name=name)
                        else:
                            operation = client.undeploy_processor_version(name=name)

                        # Wait for the Long-Running Operation (LRO) to finish
                        if self.log_extra_run_messages:
                            info_msg = ''.join([
                                f"{self.msg_start} waiting for {deployment_action} of the {self.processor_name} processsor (processor id: ",
                                f"{self.processor_id}, processor version id: {self.processor_version_id}) to complete. This process ",
                                "may take a few minutes."])
                            logging.info(info_msg)

                        _ = operation.result(timeout=MAX_TIMEOUT_SECONDS)

                        if self.log_extra_run_messages:
                            logging.info(f"{self.msg_start} processor {self.processor_name} was successfully {deployment_action_past}.")

                        success = True

                    except Exception as e:
                        err_msg = ''.join([
                            f"{self.msg_start} failed to {deployment_action_present} processor {self.processor_name} (processor id: ",
                            f"{self.processor_id}, processor version id: {self.processor_version_id}). Error message: {e}"])
                        logging.error(err_msg)

        if not success:
            err_msg = ''.join([
                f"{self.msg_start} during the method change_processor_deployment(), the processor {self.processor_name} ",
                f"could not be successfully {deployment_action_past}."])
            logging.error(err_msg)

        return success

    def check_already_processed_files(self):
        """Adjusts the self.files_to_run and self.files_to_skip attributes.

        Method that adjusts the self.files_to_run and self.files_to_skip attributes to include the full pathway within
        the corresponding Google bucket. If self.update_files_to_skip_by_local is True, this method also uses .json files
        in the self.local_out_dir to add files to self.files_to_skip. If self.update_files_to_skip_by_cloud is True, the
        method uses files in the output Google bucket to add files to self.files_to_skip. The intention is to avoid
        rerunning files that have already been processed - running Google processors can be very expensive. If
        self.update_files_to_skip_by_local and self.update_files_to_skip_by_cloud are False, then all files will be
        rerun.

        Returns:
            None
        """
        file_selections = {'to_run': self.files_to_run,
                           'to_skip': self.files_to_skip}

        for key in file_selections.keys():
            new_file_selection = []
            if isinstance(file_selections[key], list):
                new_file_selection = file_selections[key].copy()

            if key == 'to_skip':
                if self.update_files_to_skip_by_local:
                    # If update_files_to_skip_by_local is True, then the .json files saved in the local_out_dir are taken
                    # as files that have already been run. Those files are added to the files_to_skip attribute.
                    if os.path.exists(self.local_out_dir):
                        output_dir = Path(self.local_out_dir)

                        files = []
                        try:
                            files = [f.name for f in output_dir.iterdir() if f.is_file()]
                        except FileNotFoundError as e:
                            err_msg = ''.join([
                                f'{self.msg_start} there was an error during the method check_already_processed_files(). ',
                                'The method was checking for local files being present. As a result, no local files ',
                                'will be used to update the files_to_skip attribute. This error can occur the first ',
                                'time is a processor used on a group of documents - the local files are not yet ',
                                f'present. In that case, this error can be ignored. Error message: {e}'])
                            logging.error(err_msg)

                        if len(files) > 0:
                            local_files = []

                            for file in files:
                                if file.endswith('.json'):
                                    new_file = file[:-5] + self.file_extension

                                    if PROCESSING_STATS_FILE_NAME not in file:
                                        if new_file not in new_file_selection:
                                            new_file_selection.append(new_file)

                                        if new_file not in local_files:
                                            # Redundant if statement, but keeping it in case the treatment of
                                            # new_file_selection changes earlier in the method.
                                            local_files.append(new_file)

                            info_msg = ''.join([
                                f"When updating files_to_skip based on local files, found .json files for {len(local_files)} ",
                                f"documents: {local_files}"])
                            logging.info(info_msg)
                        else:
                            logging.info(f"When updating files_to_skip based on local files, found no .json files for documents.")

                if self.update_files_to_skip_by_cloud:
                    already_processed = []
                    try:
                        already_processed = self.get_already_processed_files_in_bucket()
                        already_processed = list(already_processed)
                    except Exception as e:
                        err_msg = ''.join([
                            f'{self.msg_start} there was an error while attempting to use the get_already_processed_files_in_bucket() ',
                            'method during the check_already_processed_files() method. The files_to_skip attribute will ',
                            'not be updated based on the files in the output directory in the Google bucket. Error ',
                            f'message: {e}'])
                        logging.error(err_msg)

                    if len(already_processed) > 0:
                        cloud_files = []

                        for file in already_processed:
                            new_file = file + self.file_extension

                            if new_file not in new_file_selection:
                                new_file_selection.append(new_file)

                            if new_file not in cloud_files:
                                cloud_files.append(new_file)

                        info_msg = ''.join([
                            f"When updating files_to_skip based on cloud files, found {len(cloud_files)} ",
                            f"documents: {cloud_files}"])
                        logging.info(info_msg)
                    else:
                        logging.info(f"When updating files_to_skip based on cloud files, found no documents.")

            if len(new_file_selection) > 0:
                if key == 'to_skip':
                    self.files_to_skip = new_file_selection
                elif key == 'to_run':
                    self.files_to_run = new_file_selection

    @staticmethod
    def format_splitter_results(entities, raise_err_for_page_refs=False):
        """Formats document splitter results.

        Method for formatting document splitter results.

        Args:
            entities (list): The entities attribute of the document object returned by
                google.cloud.documentai.Document.from_json().

        Keyword Args:
            raise_err_for_page_refs (bool): Specifies if an error should be raised if an entity (one from the
                entities attribute) has more than two page references (entity.page_anchor.page_refs, where entity
                is from the entities list).

        Returns:
            results (dict): Dictionary of document splitter results. The first level of keys are the indices for the
                entities (starting from 0). Each index key stores a dictionary containing the type and start and end
                pages for each entity.
        """
        results = {}
        for i, entity in enumerate(entities):
            results[i] = {
                'type': entity.type,
                'start_page': entity.page_anchor.page_refs[0].page,
                'end_page': entity.page_anchor.page_refs[0].page
            }

            if len(entity.page_anchor.page_refs) > 1:
                results[i]['end_page'] = entity.page_anchor.page_refs[-1].page

            if raise_err_for_page_refs and len(entity.page_anchor.page_refs) > 2:
                err_msg = 'During the method format_splitter_results(), an entity had more than two page references.'
                logging.error(err_msg)
                raise ValueError(err_msg)

        return results

    def save_splitter_mapping_to_db(self, original_filename_base, splitter_results):
        """Saves or upserts Document AI splitter JSON results into MongoDB collection `splitter_mappings`.

        Method that saves or upserts Document AI splitter JSON results into MongoDB collection `splitter_mappings`.

        Args:
            original_filename_base (str): base file name of the document (no extension included).
            splitter_results (dict): The results dictionary provided by the method format_splitter_results().

        Returns:
            None
        """
        try:
            from pymongo import MongoClient
            import urllib.parse
            from datetime import datetime

            db_connection = os.getenv("DB_CONNECTION") or os.getenv("UOW_DB_CONNECTION") or os.getenv("ISGS_DB_CONNECTION")
            if not db_connection:
                logging.info("No DB_CONNECTION environment variable found; skipping MongoDB splitter mapping save.")
                return False

            if db_connection.startswith("mongodb://") or db_connection.startswith("mongodb+srv://"):
                client = MongoClient(db_connection)
            else:
                username = urllib.parse.quote_plus(os.getenv("DB_USERNAME", ""))
                password = urllib.parse.quote_plus(os.getenv("DB_PASSWORD", "") or os.getenv("UOW_DB_PASSWORD", ""))
                conn_str = urllib.parse.quote_plus(db_connection)
                uri = f"mongodb+srv://{username}:{password}@{conn_str}.mongodb.net/?retryWrites=true&w=majority"
                client = MongoClient(uri)

            db_name = os.getenv("DB_NAME") or os.getenv("UOW_DB_NAME") or "uow"
            db = client[db_name]

            base_name = original_filename_base
            if base_name.endswith("_preprocessed"):
                base_name = base_name[:-13]

            segments = []
            for key, val in sorted(splitter_results.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else x[0]):
                segments.append({
                    "segment_index": int(key) if str(key).isdigit() else key,
                    "type": val.get("type"),
                    "start_page": val.get("start_page"),
                    "end_page": val.get("end_page"),
                })

            doc = {
                "original_filename_base": base_name,
                "filename": f"{base_name}{self.file_extension}",
                "segments": segments,
                "processor_name": getattr(self, "processor_name", None),
                "group_name": getattr(self, "group_name", None),
                "updated_at": datetime.now().timestamp(),
            }

            db.splitter_mappings.update_one(
                {"original_filename_base": base_name},
                {"$set": doc},
                upsert=True
            )
            logging.info(f"Saved splitter mapping for '{base_name}' to MongoDB collection splitter_mappings.")
            client.close()
            return True
        except Exception as e:
            err_msg = ''.join([
                f"{self.msg_start} there was an error during the method save_splitter_mapping_to_db(). The splitter "
                f"mapping results for {original_filename_base} will not be saved to MongoDB. Error message: {e}"])
            logging.error(err_msg)
            return False

    def format_extractor_results(self, entities):
        """Formats document extractor results.

        Method for formatting document extractor results.

        Args:
            entities (list): the entities attribute of the document object returned by
                google.cloud.documentai.Document.from_json().

        Returns:
            results (list): list containing dictionaries for each entity in entities. Each dictionary contains the
                document extractor results, containing the following keys:type, confidence, mention_text, and
                normalized_value. Each key corresponds with the attribute of the same name for the corresponding entity.
        """
        results = []
        if isinstance(entities, Document.Entity):
            entities = [e for e in entities.properties]

        for entity in entities:
            if not entity.properties:
                entity_data = {
                    'type': entity.type,
                    'confidence': entity.confidence,
                    'mention_text': entity.mention_text,
                    'normalized_value': entity.normalized_value.text
                }
                results.append(entity_data)

            else:
                results.extend(self.format_extractor_results(entity))

        return results

    @staticmethod
    def format_classifier_results(entities):
        """Formats document classifier results.

        Method for formatting classifier results for json file output files.

        Args:
            entities (list): the entities attribute of the document object returned by
                google.cloud.documentai.Document.from_json().

        Returns:
            results (dict): dictionary of document classifier results, containing the keys document-type (entity.type)
                and confidence (entity.confidence). The dictionary only stores the document-type and confidence attributes
                for the entity with the highest confidence value.
        """
        results = {
            'document-type': None,
            'confidence': 0
        }

        for entity in entities:
            if entity.confidence > results['confidence']:
                results['document-type'] = entity.type
                results['confidence'] = entity.confidence

        return results

    @staticmethod
    def get_gcs_files_from_prefix(gcs_input_prefix: str, max_files: int = None):
        """Provides the full URIs for all files from a GCS prefix.

        Method that assesses all files from a Google Cloud Storage (GCS) prefix and returns their full GCS URIs
        (Uniform Resource Identifiers).

        Args:
            gcs_input_prefix (str): Google Cloud Storage (GCS) prefix (e.g., 'gs://bucket/prefix/')
            max_files (int): Maximum number of files to return (None for all)

        Returns:
            file_uris (list): List of GCS URIs (e.g., ['gs://bucket/prefix/file1.pdf', ...])
        """
        # Parse bucket and prefix from gs:// URI
        matches = re.match(r"gs://(.*?)/(.*)", gcs_input_prefix)
        if not matches:
            raise ValueError(f"Invalid GCS prefix format: {gcs_input_prefix}")

        bucket_name, prefix = matches.groups()

        storage_client = storage.Client()
        blobs = storage_client.list_blobs(bucket_name, prefix=prefix)

        file_uris = []
        for blob in blobs:
            # Skip directories (blobs ending with /)
            if blob.name.endswith('/'):
                continue
            file_uri = f"gs://{bucket_name}/{blob.name}"
            file_uris.append(file_uri)

            if max_files and len(file_uris) >= max_files:
                break

        return file_uris

    @staticmethod
    def chunk_list(lst, chunk_size):
        """Split a list into chunks of specified size.

        Method that splits a list into chunks of specified size.

        Args:
            lst (list): the list to be split.
            chunk_size (int): the size of the chunk to split.

        Yields:
            lst (list): the list after being split into chunks of specified size.
        """
        for i in range(0, len(lst), chunk_size):
            yield lst[i:i + chunk_size]

    def preprocess_documents(self, adaptive: bool = True, filter_blank: bool = True, resolution: str = "auto",
                             keep_color: bool = False, text_extract: bool = False, poppler_path: Optional[str] = None):
        """Runs the PDF preprocessing pipeline (rectify_pdfs.py) on original documents in GCS.

        Reads PDFs from gs://{bucket_name}/Original Documents/{group_name} (or gs://{bucket_name}/Original Documents
        if group_name is None) and uploads preprocessed PDFs to gs://{bucket_name}/Preprocessed Documents/{group_name}
        (or gs://{bucket_name}/Preprocessed Documents if group_name is None).

        Keyword Args:
            adaptive (bool): Enables adaptive contrast/thresholding (-a flag in rectify_pdfs.py). Defaults to True.
            filter_blank (bool): Enables blank page filtering (-f flag in rectify_pdfs.py). Defaults to True.
            resolution (str): Working DPI resolution ('auto' or integer string). Defaults to 'auto'.
            keep_color (bool): Preserves color output instead of bilevel/grayscale compression. Defaults to False.
            text_extract (bool): Enables hybrid digital-native text extraction. Defaults to False.
            poppler_path (str or None): Path to Poppler bin directory.

        Returns:
            None
        """
        if self.group_name:
            input_gcs_uri = f"gs://{self.bucket_name}/{BUCKET_INPUT_DIR_RUN_PROC_RAW}/{self.group_name}"
            output_gcs_uri = f"gs://{self.bucket_name}/{BUCKET_INPUT_DIR_RUN_PROC_PREP}/{self.group_name}"
        else:
            input_gcs_uri = f"gs://{self.bucket_name}/{BUCKET_INPUT_DIR_RUN_PROC_RAW}"
            output_gcs_uri = f"gs://{self.bucket_name}/{BUCKET_INPUT_DIR_RUN_PROC_PREP}"

        if poppler_path is None:
            poppler_path = r"./poppler/Library/bin"

        logging.info(
            f"{self.msg_start} beginning PDF preprocessing (rectify_pdfs): "
            f"input='{input_gcs_uri}', output='{output_gcs_uri}', project_id='{self.project_id}', "
            f"adaptive={adaptive}, filter_blank={filter_blank}"
        )

        from ogrre_preprocess import DocumentDeskewerAndCompiler

        preprocessor = DocumentDeskewerAndCompiler(
            input_dir=input_gcs_uri,
            output_dir=output_gcs_uri,
            project_id=str(self.project_id),
            use_logfile=False,
            log_file_path=None,
        )
        preprocessor.process_and_rebuild_pdfs(
            input_dir=input_gcs_uri,
            output_dir=output_gcs_uri,
            poppler_path=poppler_path,
            adaptive=adaptive,
            filter_blank=filter_blank,
            resolution=resolution,
            keep_color=keep_color,
            text_extract=text_extract,
        )

    def batch_process_documents_with_auto_batching(self, deactivate_processor=True, timeout: int = 10 ** 6,
                                                   require_explicit_files: Optional[bool] = None):
        """Runs the method batch_process_documents() on batches of documents.

        Wrapper method that automatically batches large file sets. Lists all files
        from self.gcs_input_prefix and processes them in batches with run_batch_process_documents().

        Keyword Args:
            deactivate_processor (bool): Specifies if the processor should be deactivated at the end of the run.
            timeout (int): time in seconds to wait for operation to complete. If it does not
                complete within the timeout period, the operation will result in an exception.
            require_explicit_files (bool or None): If True (or if self.require_explicit_files is True when this is None),
                raises a ValueError unless self.files_to_run is a non-empty list of filenames.

        Returns:
            None
        """
        if self.log_extra_run_messages:
            info_msg = ''.join([
                f'{self.msg_start} using the "{self.processor_name}" processor on the "{self.group_name}" document ',
                'group. Beginning the method batch_process_documents_with_auto_batching().'])
            logging.info(info_msg)

        # During this method, inputs can come from different directories in the Google bucket
        if self.prev_processor_name is None or self.label_from_prev_processor is None:
            # Running the processor on documents that have not been split yet
            self.bucket_input_dir = BUCKET_INPUT_DIR_RUN_PROC_PREP if self.use_preprocessed_docs else BUCKET_INPUT_DIR_RUN_PROC_RAW

            # The Google Cloud path prefix identifying a batch of input files to process. Specifically, it is used for
            # the "gcs_uri_prefix" argument of google.cloud.documentai.DocumentOutputConfig().
            if self.group_name:
                self.gcs_input_prefix = f'gs://{self.bucket_name}/{self.bucket_input_dir}/{self.group_name}'
            else:
                self.gcs_input_prefix = f'gs://{self.bucket_name}/{self.bucket_input_dir}'
        else:
            # Running the processor on documents that have already been split
            self.bucket_input_dir = BUCKET_INPUT_DIR_SPLIT_DOCS

            # When the input is the output from a previous processor, take it from the "Split Documents" directory.
            if self.group_name:
                self.gcs_input_prefix = f'gs://{self.bucket_name}/{self.bucket_input_dir}/{self.group_name}/{self.prev_processor_name}/{self.label_from_prev_processor}'
            else:
                self.gcs_input_prefix = f'gs://{self.bucket_name}/{self.bucket_input_dir}/{self.prev_processor_name}/{self.label_from_prev_processor}'

        self.bucket_output_dir = BUCKET_OUTPUT_DIR_RUN_PROC

        # Used for the "gcs_uri" argument (or "gcsUri") of google.cloud.documentai.DocumentOutputConfig().
        if self.group_name:
            self.gcs_output_uri = f'gs://{self.bucket_name}/{self.bucket_output_dir}/{self.processor_name}/{self.group_name}'
        else:
            self.gcs_output_uri = f'gs://{self.bucket_name}/{self.bucket_output_dir}/{self.processor_name}'

        enforce_explicit_files = (
            self.require_explicit_files if require_explicit_files is None else bool(require_explicit_files)
        )
        if enforce_explicit_files:
            valid_files_to_run = (
                [f for f in self.files_to_run if isinstance(f, str) and f.strip()]
                if isinstance(self.files_to_run, list)
                else []
            )
            if not valid_files_to_run:
                err_msg = ''.join([
                    f'{self.msg_start} require_explicit_files is True, but files_to_run was not provided as a ',
                    f'non-empty list of filenames (got: {self.files_to_run}). Refusing to process all files in ',
                    f'{self.gcs_input_prefix}.'])
                logging.error(err_msg)
                raise ValueError(err_msg)

        # If the processor is already deployed, checking does not add much time
        success = self.change_processor_deployment(deploy=True)

        if not success:
            err_msg = ''.join([
                f"{self.msg_start} could not activate the processor {self.processor_name}, so the method ",
                "batch_process_documents_with_auto_batching() will not finish successfully."])
            logging.error(err_msg)
            return

        # Update self.files_to_run and self.files_to_skip to include the proper Google bucket pathway. If
        # self.update_files_to_skip_by_local is True, self.files_to_skip will also include the files names for the
        # .json files already present in self.local_out_dir.
        self.check_already_processed_files()

        logging.info(f"Listing files from {self.gcs_input_prefix}...")
        all_files = self.get_gcs_files_from_prefix(self.gcs_input_prefix)
        logging.info(f"Found {len(all_files)} files from {self.gcs_input_prefix}: {all_files}")

        info_msg_start = 'Found '
        if isinstance(self.files_to_skip, list) and not isinstance(self.files_to_run, list):
            info_msg = ''.join([
                f"With update_files_to_skip_by_local and update_files_to_skip_by_cloud given as {self.update_files_to_skip_by_local} "
                f"and {self.update_files_to_skip_by_cloud}, respectively, the files_to_skip list (length: ",
                f"{len(self.files_to_skip)}) was: {self.files_to_skip}"])
            logging.info(info_msg)

            all_files_redo = []
            for file in all_files:
                skip_file = False
                for skipped_file in self.files_to_skip:
                    # skipped_file will only include the file name and extension, not the full path
                    if skipped_file in file and not skip_file:
                        skip_file = True

                if not skip_file:
                    all_files_redo.append(file)

            all_files = all_files_redo

            info_msg_start = f'Given the files_to_skip list provided, found '

        # If it is given, only run the files in the self.files_to_run list.
        if isinstance(self.files_to_run, list):
            logging.info(f"The files_to_run list (length: {len(self.files_to_run)}) was given as: {self.files_to_run}")

            all_files_redo = []
            for file in all_files:
                # files from all_files will include the full pathway relative to the input Google bucket directory
                run_file = False
                for file_to_run in self.files_to_run:
                    # skipped_file will only include the file name and extension, not the full path
                    if file_to_run in file and not run_file:
                        run_file = True

                if run_file:
                    all_files_redo.append(file)

            all_files = all_files_redo

            info_msg_start = f'Given the files_to_run list provided, found '

        total_files = len(all_files)
        logging.info(f"{info_msg_start} {total_files} files to process")

        if total_files == 0:
            logging.info("No files found to process")

            if deactivate_processor:
                _ = self.change_processor_deployment(deploy=False)

            # Reset these attributes
            self.bucket_input_dir = self.bucket_output_dir = self.gcs_input_prefix = self.gcs_output_uri = None

            return

        if total_files <= self.max_batch_size:
            logging.info(f"File count ({total_files}) is within limit ({self.max_batch_size}), processing in single batch")

            if isinstance(self.files_to_skip, list) or isinstance(self.files_to_run, list):
                # Run all files specified in a single batch
                self.run_batch_process_documents(
                    gcs_input_uri=None,       # Not used when providing gcs_documents
                    gcs_input_prefix=None,    # Not used when providing gcs_documents
                    timeout=timeout,
                    gcs_file_list=all_files,  # Pass the file list
                )
            else:
                # Process as single batch using prefix (original behavior)
                self.run_batch_process_documents(
                    gcs_input_prefix=self.gcs_input_prefix,
                    timeout=timeout,
                )

            if deactivate_processor:
                _ = self.change_processor_deployment(deploy=False)

            self.bucket_input_dir = self.bucket_output_dir = self.gcs_input_prefix = self.gcs_output_uri = None

            return

        else:
            # Process in batches
            num_batches = (total_files + self.max_batch_size - 1) // self.max_batch_size
            logging.info(f"Processing {total_files} files in {num_batches} batches of up to {self.max_batch_size} files each")

            for batch_num, file_batch in enumerate(self.chunk_list(all_files, self.max_batch_size), 1):
                logging.info(f"{'=' * 60}")
                logging.info(f"Processing batch {batch_num}/{num_batches} ({len(file_batch)} files)")
                logging.info(f"{'=' * 60}")

                # Process this batch using gcs_documents (specific file list)
                self.run_batch_process_documents(
                    gcs_input_uri=None,        # Not used when providing gcs_documents
                    gcs_input_prefix=None,     # Not used when providing gcs_documents
                    timeout=timeout,
                    gcs_file_list=file_batch,  # Pass the file list
                )

            if deactivate_processor:
                _ = self.change_processor_deployment(deploy=False)

            self.bucket_input_dir = self.bucket_output_dir = self.gcs_input_prefix = self.gcs_output_uri = None

            return

    def run_batch_process_documents(self, gcs_input_uri: Optional[str] = None, gcs_input_prefix: Optional[str] = None,
                                    timeout: int = 10 ** 6, gcs_file_list: Optional[list] = None):
        """Runs the batch_process_documents() documents on the input documents.

        Processes the input documents using the batch_process_documents() method of the
        google.cloud.documentai.DocumentProcessorServiceClient class.

        Keyword Args:
            gcs_input_uri (str or None): If given as a string, used as the Google Cloud path prefix identifying a batch
                of input files to process (used for the "gcs_uri_prefix" argument of google.cloud.documentai.DocumentOutputConfig()).
                When gcs_file_list is given as a list, this argument is given as None. This argument is not currently
                used in batch_process_documents_with_auto_batching() (except for providing it as None).
            gcs_input_prefix (str or None): the Google Cloud path prefix identifying a batch of input files to process
                (the "gcs_input_prefix" argument of google.cloud.documentai.DocumentOutputConfig()). When gcs_file_list
                is given as a list, this argument is given as None.
            timeout (int): time in seconds to wait for operation to complete. If it does not
                complete within the timeout period, the operation will result in an exception.
            gcs_file_list (list or None): file list to process. When gcs_file_list is given as a list, gcs_input_uri
                and gcs_input_prefix are given as None. When the gcs_file_list is given as None, those arguments are
                given as strings.

        Returns:
            None
        """
        if self.log_extra_run_messages:
            info_msg = f'{self.msg_start} beginning the method run_match_process_documents() with: '
            num_used = 0

            info_msg_addition = ''
            if gcs_input_uri is not None:
                info_msg_addition = f'gcs_input_uri = "{gcs_input_uri}"'
                num_used +=1

            if gcs_input_prefix is not None:
                msg_start = ', ' if num_used > 0 else ''
                info_msg_addition += f'{msg_start}gcs_input_prefix = "{gcs_input_prefix}"'
                num_used += 1

            if isinstance(gcs_file_list, list):
                msg_start = ', ' if num_used > 0 else ''
                info_msg_addition += f'{msg_start}gcs_file_list is a list of length {len(gcs_file_list)} (['

                # To prevent the message from being too long, only show a few elements
                num_elements_to_show = 3
                if len(gcs_file_list) < num_elements_to_show:
                    num_elements_to_show = len(gcs_file_list)

                for i in range(num_elements_to_show):
                    info_msg_addition += f'{gcs_file_list[i]}, '

                if num_elements_to_show == len(gcs_file_list):
                    info_msg_addition += '])'
                else:
                    info_msg_addition += '...])'

            info_msg += info_msg_addition
            logging.info(info_msg)

        client = self.get_client()

        if client is None:
            err_msg = ''.join([
                f"{self.msg_start} could not retrieve a client for Google Cloud Document AI, so the method ', "
                "run_batch_process_documents() will not finish successfully."])
            logging.error(err_msg)
            return

        if gcs_file_list:
            # Process a specific list of GCS file URIs
            gcs_documents_list = [
                documentai.GcsDocument(gcs_uri=uri, mime_type=self.input_mime_type)
                for uri in gcs_file_list
            ]
            gcs_documents = documentai.GcsDocuments(documents=gcs_documents_list)
            input_config = documentai.BatchDocumentsInputConfig(gcs_documents=gcs_documents)

        elif gcs_input_uri:
            # Specify specific GCS URIs to process individual documents
            gcs_document = documentai.GcsDocument(
                gcs_uri=gcs_input_uri, mime_type=self.input_mime_type)

            # Load GCS Input URI into a List of document files
            gcs_documents = documentai.GcsDocuments(documents=[gcs_document])
            input_config = documentai.BatchDocumentsInputConfig(gcs_documents=gcs_documents)

        else:
            # Specify a GCS URI Prefix to process an entire directory
            gcs_prefix = documentai.GcsPrefix(gcs_uri_prefix=gcs_input_prefix)
            input_config = documentai.BatchDocumentsInputConfig(gcs_prefix=gcs_prefix)

        # Cloud Storage URI for the Output Directory
        gcs_output_config = documentai.DocumentOutputConfig.GcsOutputConfig(
            gcs_uri=self.gcs_output_uri, field_mask=self.field_mask)

        # Where to write results
        output_config = documentai.DocumentOutputConfig(gcs_output_config=gcs_output_config)

        if self.processor_version_id:
            # The full resource name of the processor version, e.g.:
            # projects/{project_id}/locations/{location}/processors/{processor_id}/processorVersions/{processor_version_id}
            name = client.processor_version_path(
                self.project_id, self.location, self.processor_id, self.processor_version_id)
        else:
            # The full resource name of the processor, e.g.:
            # projects/{project_id}/locations/{location}/processors/{processor_id}
            name = client.processor_path(self.project_id, self.location, self.processor_id)

        request = documentai.BatchProcessRequest(name=name, input_documents=input_config,
                                                 document_output_config=output_config)

        # BatchProcess returns a Long Running Operation (LRO)
        operation = client.batch_process_documents(request)

        # Continually polls the operation until it is complete. This could take some time for larger files.
        # Format: projects/{project_id}/locations/{location}/operations/{operation_id}
        try:
            logging.info(f"Waiting for operation {operation.operation.name} to complete...")
            operation.result(timeout=timeout)
        # Catch exception when operation doesn't finish before timeout
        except (RetryError, InternalServerError) as e:
            logging.error(e.message)

        # NOTE: Can also use callbacks for asynchronous processing
        def my_callback(future):
          result = future.result()

        # This functionality was silenced in the original code
        if self.add_done_callback:
            operation.add_done_callback(my_callback)

        # Once the operation is complete, get output document information from operation metadata
        metadata = documentai.BatchProcessMetadata(operation.metadata)

        if metadata.state != documentai.BatchProcessMetadata.State.SUCCEEDED:
            err_msg = ''.join([
                f"{self.msgs_start} there was an error during the method run_batch_process_documents(). Batch Process "
                f"Failed: {metadata.state_message}"])
            logging.error(err_msg)
            raise ValueError(err_msg)

        storage_client = storage.Client()

        if self.log_extra_run_messages:
            info_msg = ''.join([
                "Going through the output files (iterating through the processes in ",
                "google.cloud.documentai.BatchProcessMetadata.individual_process_statuses): \n"])
            logging.info(info_msg)

        # One process per Input Document
        for process in list(metadata.individual_process_statuses):
            # output_gcs_destination format: gs://BUCKET/PREFIX/OPERATION_NUMBER/INPUT_FILE_NUMBER/
            # The Cloud Storage API requires the bucket name and URI prefix separately

            # Google example fails to account for the fact the string below does not
            # have a backslash. This results in the prefix matching blobs which
            # have a common prefix regardless for example /bucket/sub_dir/1 and
            # /bucket/sub_dir/10 would return a match when `list_blobs()` is called.
            matches = re.match(r"gs://(.*?)/(.*)", process.output_gcs_destination + '/')

            if self.log_extra_run_messages:
                # Can help when tracking down which specific documents have issues - if there is a problem,
                # process.matches will likely be None and the process.status will cite a specific error code. When an,
                # error occurs, the process.input_gcs_source will show which document had the problem and the
                # process.output_gcs_destination might be blank ('').
                logging.info(f'process.input_gcs_source : "{process.input_gcs_source}"')
                logging.info(f'process.output_gcs_destination: "{process.output_gcs_destination}"')
                logging.info(f'matches for output_gcs_destination: "{matches}"')
                logging.info(f'process.status: "{process.status}"\n')

            if not matches:
                logging.error(
                    f"{self.msg_start} during the method run_batch_process_documents(), could not parse output GCS destination: ",
                    process.output_gcs_destination,
                )
                continue

            output_bucket, output_prefix = matches.groups()

            # Get List of Document Objects from the Output Bucket
            output_blobs = storage_client.list_blobs(output_bucket, prefix=output_prefix)

            # Get the input file
            input_gcs_path = process.input_gcs_source
            logging.info(f'Writing the output JSON files for the input gcs path: {input_gcs_path}')

            # Document AI may output multiple JSON files per source file
            for blob in output_blobs:
                # Document AI should only output JSON files to GCS
                if blob.content_type != "application/json":
                    logging.info(
                        f"Skipping non-supported file: {blob.name} - Mimetype: {blob.content_type}"
                    )
                    continue

                # Download JSON File as bytes object and convert to Document Object
                logging.info(f"Fetching {blob.name}")
                document = documentai.Document.from_json(
                    blob.download_as_bytes(), ignore_unknown_fields=True
                )

                # For a full list of Document object attributes, please reference this page:
                # https://cloud.google.com/python/docs/reference/documentai/latest/google.cloud.documentai_v1.types.Document

                # Read the text recognition output from the processor
                if self.log_text:
                    logging.info(f"The document contains the following text: \n{document.text}\n")

                if self.processor_type in SPLITTER_PROCESSOR_TYPES:
                    results = self.format_splitter_results(document.entities, raise_err_for_page_refs=self.raise_err_for_page_refs)
                elif self.processor_type == EXTRACTOR_PROCESSOR_TYPES:
                    results = self.format_extractor_results(document.entities)
                elif self.processor_type in CLASSIFIER_PROCESSOR_TYPES:
                    results = self.format_classifier_results(document.entities)
                else:
                    err_msg = ''.join([
                        f'{self.msg_start} the processor type provided ("{self.processor_type}") was not recognized as ',
                        'a valid type (e.g., "splitter", "classifier," or "extractor").'])
                    logging.error(err_msg)
                    raise ValueError(err_msg)

                fname = Path(input_gcs_path).with_suffix('.json').name
                file_path = Path(self.local_out_dir).joinpath(fname)

                with open(file_path, 'w') as fw:
                    fw.write(json.dumps(results, indent=4))

                if self.processor_type in SPLITTER_PROCESSOR_TYPES:
                    self.save_splitter_mapping_to_db(Path(input_gcs_path).with_suffix('.json').stem, results)


    # From here down, the material was adapted from the Jupyter Notebooks used to run the processors (e.g.,
    # manage-newts.ipynb). The material above was adapted from batch_processing.py.
    def list_folders_and_files(self):
        """Provides information about the number of files in the Google Cloud bucket being used for inputs.

        Method that provides a dictionary where the keys are the folder names under the Google Cloud bucket directory
        being used for input (f"gs://{self.bucket_name}/{self.bucket_input_dir}/") and the values are the number of files
        in the corresponding folder. Also returns the total number of files.

        Returns:
            folder_counts (dict): Dictionary with folder paths as keys and file counts as values
            total_files (int): Total number of files in the folder
        """
        if self.log_extra_run_messages:
            logging.info(f'{self.msg_start} beginning the list_folders_and_files() method...')

        storage_client = storage.Client()

        if self.prev_processor_name is None or self.label_from_prev_processor is None:
            prefix = f'{self.bucket_input_dir}/{self.group_name}' if self.group_name else f'{self.bucket_input_dir}'
        else:
            prefix = f'{self.bucket_input_dir}/{self.group_name}/{self.prev_processor_name}/{self.label_from_prev_processor}' if self.group_name else f'{self.bucket_input_dir}/{self.prev_processor_name}/{self.label_from_prev_processor}'

        blobs = storage_client.list_blobs(self.bucket_name, prefix=prefix)

        folder_counts = defaultdict(int)
        total_files = 0

        for blob in blobs:
            # Skip if it's a directory marker (ends with /)
            if blob.name.endswith('/'):
                continue

            # Get the folder path (everything before the last /)
            path_parts = blob.name.split('/')

            if len(path_parts) > 1:
                # File is in a subfolder
                folder = '/'.join(path_parts[:-1])
                folder_counts[folder] += 1
            else:
                # File is in root
                folder_counts['[root]'] += 1

            total_files += 1

        folder_counts = dict(folder_counts)

        return folder_counts, total_files

    def check_file_mapping(self, sample_size=None):
        """Verifies if the JSON files have matching documents in the Google bucket used.

        Quick check to verify JSON files have matching documents in the Google Cloud Storage bucket used.

        Keyword Args:
            sample_size (int): Number of files to check from each folder (None for all)

        Returns:
            file_status_dict (dict): Dictionary with the keys 'checked', 'found', and 'missing',
        """
        if self.log_extra_run_messages:
            logging.info(f'{self.msg_start} beginning the check_file_mapping() method...')

        storage_client = storage.Client()

        local_path = Path(self.local_out_dir)

        total_checked = 0
        total_found = 0
        total_missing = 0
        missing_examples = []

        proceed_check = True
        if not local_path.exists():
            logging.error(f"{self.msg_start} during the method check_file_mapping() this local folder was not found: {self.local_out_dir}")
            proceed_check = False

        if proceed_check:
            # Get all self.file_extension filenames from GCS (one API call per folder)
            if self.prev_processor_name is None or self.label_from_prev_processor is None:
                gcs_prefix = f'{self.bucket_input_dir}/{self.group_name}/' if self.group_name else f'{self.bucket_input_dir}/'
            else:
                gcs_prefix = f'{self.bucket_input_dir}/{self.group_name}/{self.prev_processor_name}/{self.label_from_prev_processor}/' if self.group_name else f'{self.bucket_input_dir}/{self.prev_processor_name}/{self.label_from_prev_processor}/'

            logging.info(f"Loading {self.file_extension} files from gs://{self.bucket_name}/{gcs_prefix}...")

            blobs = storage_client.list_blobs(self.bucket_name, prefix=gcs_prefix)

            # Create a set of self.file_extension filenames for fast lookup
            doc_filenames = {blob.name.split('/')[-1] for blob in blobs if blob.name.endswith(self.file_extension)}
            logging.info(f"Found {len(doc_filenames)} {self.file_extension} files in GCS")

            # Get all JSON files locally
            json_files = list(local_path.glob('*.json'))
            logging.info(f"Found {len(json_files)} JSON files locally")

            if sample_size:
                json_files = json_files[:sample_size]
                logging.info(f"Checking first {sample_size} files")

            folder_found = 0
            folder_missing = 0

            # Quick lookup using the set
            for json_path in json_files:
                doc_filename = json_path.stem + self.file_extension

                if doc_filename in doc_filenames:
                    folder_found += 1

                elif PROCESSING_STATS_FILE_NAME not in doc_filename:
                    folder_missing += 1
                    if len(missing_examples) < 5:
                        gcs_path = f"{gcs_prefix}/{doc_filename}"
                        missing_examples.append((json_path.name, gcs_path))

                total_checked += 1

            total_found += folder_found
            total_missing += folder_missing

            if self.log_extra_run_messages:
                logging.info(f"Result: {folder_found:4} found, {folder_missing:4} missing\n")

                logging.info(f"{'=' * 80}")
                logging.info(f"TOTAL SUMMARY")
                logging.info(f"{'=' * 80}")
                logging.info(f"Files checked:  {total_checked}")

                if total_checked != 0:
                    logging.info(f"{self.file_extension} files found:     {total_found} ({100 * total_found / total_checked:.1f}%)")
                    logging.info(f"{self.file_extension} files missing:   {total_missing} ({100 * total_missing / total_checked:.1f}%)")
                else:
                    logging.info(f"{self.file_extension} files found:     {total_found}")
                    logging.info(f"{self.file_extension} files missing:   {total_missing}")

                if missing_examples:
                    logging.info(f"Example missing files:")
                    for json_name, gcs_path in missing_examples:
                        logging.info(f"  {json_name} to {gcs_path}")

        file_status_dict = {
            'checked': total_checked,
            'found': total_found,
            'missing': total_missing,
        }

        return file_status_dict

    def check_for_duplicates(self):
        """Checks for files processed multiple times, returns a dictionary with information about those files.

        Method that checks if any files have been processed multiple times (duplicates) and shows which
        original files have duplicate processing.

        Returns:
            duplicate_check_results (dict or None): Dictionary with the keys 'total_files' (stores the total number of
                files), 'duplicate_files' (stores the total number of files that have been processed multiple times
                / duplicated), and 'duplicates'. The 'duplicates' key stores a dictionary with information about
                duplicated files, where the keys are the original file names and the values are lists of length two,
                where the first element is the document type (from self.processor_labels) and the second element is
                the number of times the file was processed. If the self.processor_labels attribute has not been set
                as a list, returned as a None value.
        """
        duplicate_check_results = None

        if self.log_extra_run_messages:
            logging.info(f'{self.msg_start} beginning the check_for_duplicates() method...')

        proceed_check = True
        if not isinstance(self.processor_labels, list):
            err_msg = ''.join([
                f'{self.msg_start} there was an error during the method check_for_duplicates(). That method requires ',
                'the processor_labels attribute (set with the processor_labels keyword argument) to be a list. The ',
                f'processor_labels attribute was of type "{type(self.processor_labels)}". The check_for_duplicates() ',
                'method will not proceed.'])
            logging.error(err_msg)
            proceed_check = False

        if proceed_check:
            storage_client = storage.Client()

            if self.bucket_output_dir == BUCKET_OUTPUT_DIR_RUN_PROC:
                # Different folder structured used for run_processors output
                output_prefix = f'{self.bucket_output_dir}/{self.processor_name}/{self.group_name}/' if self.group_name else f'{self.bucket_output_dir}/{self.processor_name}/'
            else:
                output_prefix = f'{self.bucket_output_dir}/{self.group_name}/{self.processor_name}/' if self.group_name else f'{self.bucket_output_dir}/{self.processor_name}/'

            logging.info(f"Checking for duplicates in gs://{output_prefix}...\n")

            # List all blobs in output directory
            blobs = storage_client.list_blobs(self.bucket_name, prefix=output_prefix)

            # Track: original_name -> list of (doc_type, occurrence) tuples
            file_processing = defaultdict(list)

            for blob in blobs:
                if blob.name.endswith(self.file_extension):
                    filename = blob.name.split('/')[-1]
                    filename_no_ext = filename[:-len(self.file_extension)]

                    # Try to extract original name and doc info
                    found = False
                    for doc_type in self.processor_labels:
                        suffix_pattern = f"_{doc_type}_"
                        if suffix_pattern in filename_no_ext:
                            idx = filename_no_ext.rfind(suffix_pattern)
                            after_pattern = filename_no_ext[idx + len(suffix_pattern):]
                            if after_pattern.isdigit():
                                original_name = filename_no_ext[:idx]
                                occurrence = int(after_pattern)
                                file_processing[original_name].append((doc_type, occurrence))
                                found = True
                                break

                    if not found:
                        # Fallback parsing
                        parts = filename_no_ext.rsplit('_', 2)
                        if len(parts) >= 3 and parts[-1].isdigit():
                            original_name = parts[0]
                            doc_type = parts[1]
                            occurrence = int(parts[-1])
                            file_processing[original_name].append((doc_type, occurrence))

            # Check for duplicates
            duplicates = {}
            for original_name, doc_list in file_processing.items():
                # Check if any doc_type appears more than once with the same occurrence
                doc_type_occurrences = defaultdict(list)
                for doc_type, occurrence in doc_list:
                    doc_type_occurrences[doc_type].append(occurrence)

                # Find duplicates (same doc_type with duplicate occurrence numbers)
                has_duplicates = False
                duplicate_info = []
                for doc_type, occurrences in doc_type_occurrences.items():
                    if len(occurrences) != len(set(occurrences)):
                        # Has duplicate occurrences
                        has_duplicates = True
                        duplicate_info.append((doc_type, occurrences))

                if has_duplicates:
                    duplicates[original_name] = duplicate_info

            if self.log_extra_run_messages:
                logging.info(f"{'=' * 80}")
                logging.info(f"DUPLICATE CHECK RESULTS")
                logging.info(f"{'=' * 80}\n")

                logging.info(f"Total unique original files: {len(file_processing)}")
                logging.info(f"Files with duplicates: {len(duplicates)}\n")

                if duplicates:
                    logging.info(f"{'=' * 80}")
                    logging.info("FILES WITH DUPLICATES (first 20):")
                    logging.info(f"{'=' * 80}\n")

                    for i, (original_name, duplicate_info) in enumerate(list(duplicates.items())[:20]):
                        logging.info(f"{original_name}")
                        for doc_type, occurrences in duplicate_info:
                            logging.info(f"  {doc_type}: occurrences {occurrences} (expected unique)")

                    if len(duplicates) > 20:
                        logging.info(f"... and {len(duplicates) - 20} more files with duplicates\n")
                else:
                    logging.info("No duplicates found.\n")

            duplicate_check_results = {
                'total_files': len(file_processing),
                'duplicate_files': len(duplicates),
                'duplicates': duplicates,
            }

        return duplicate_check_results

    def get_already_processed_files_in_bucket(self):
        """Checks the output Google bucket for files that have already been processed, returns a set of the base file names for those files.

        Method that checks the Google gucket for original filenames that have already been processed. Returns a set of
        base filenames (without document type suffix) for those files.

        Returns:
            processed (set): Set of original filenames that have already been processed. If the self.processor_labels
                attribute has not been set as a list, returned as a None value.
        """
        processed = None

        if self.log_extra_run_messages:
            logging.info(f'{self.msg_start} beginning the get_already_processed_files_in_bucket() method...')

        proceed_check = True
        if not isinstance(self.processor_labels, list):
            err_msg = ''.join([
                f'{self.msg_start} there was an error during the method check_for_duplicates(). That method requires ',
                'the processor_labels attribute (set with the processor_labels keyword argument) to be a list. The ',
                f'processor_labels attribute was of type "{type(self.processor_labels)}". The check_for_duplicates() ',
                'method will not proceed.'])
            logging.error(err_msg)
            proceed_check = False

        if proceed_check:
            storage_client = storage.Client()

            # Even though the bucket_output_dir during batch_process_documents_with_auto_batching() is
            # Bgs://BUCKET_OUTPUT_DIR_RUN_PROC/processor_name/group_name, that directory (if present) will have .json
            # files - not documents like .pdfs. The final .pdfs after splitting go into BUCKET_OUTPUT_DIR_SPLIT_DOCS,
            # so check that directory.
            output_prefix = f'{BUCKET_OUTPUT_DIR_SPLIT_DOCS}/{self.group_name}/{self.processor_name}/' if self.group_name else f'{BUCKET_OUTPUT_DIR_SPLIT_DOCS}/{self.processor_name}/'

            logging.info(f"Checking already processed {self.file_extension} files in gs://{self.bucket_name}/{output_prefix}...")

            # List all blobs in output directory
            blobs = storage_client.list_blobs(self.bucket_name, prefix=output_prefix)

            # Extract original filenames from split files
            # Pattern: <original_name>_<doc_type>_<occurrence>.pdf
            # E.g., "PLUGGING RECORD_930000042610_1_Formation_Record_V1_1.pdf"
            #    -> "PLUGGING RECORD_930000042610_1"
            processed = set()

            for blob in blobs:
                if blob.name.endswith(self.file_extension):
                    filename = blob.name.split('/')[-1]

                    # Remove the extension
                    filename_no_ext = filename[:-len(self.file_extension)]

                    # Try to match and remove doc_type_occurrence pattern
                    # Pattern: _<doc_type>_<digit(s)>
                    found = False
                    for doc_type in self.processor_labels:
                        # Check if filename ends with _<doc_type>_<digit>
                        suffix_pattern = f"_{doc_type}_"

                        if suffix_pattern in filename_no_ext:
                            # Find the last occurrence of this pattern
                            idx = filename_no_ext.rfind(suffix_pattern)

                            # Everything after this should be just the occurrence number
                            after_pattern = filename_no_ext[idx + len(suffix_pattern):]
                            if after_pattern.isdigit():
                                # Extract the original name (everything before the pattern)
                                original_name = filename_no_ext[:idx]
                                processed.add(original_name)
                                found = True
                                break

                    if not found:
                        # Fallback: just remove last two underscore-separated parts
                        # This handles any new doc types we haven't seen yet
                        parts = filename_no_ext.rsplit('_', 2)
                        if len(parts) >= 3 and parts[-1].isdigit():
                            original_name = parts[0]
                            processed.add(original_name)

            if self.log_extra_run_messages:
                logging.info(f"Found {len(processed)} already processed files")

        return processed

    def split_docs_from_gcs_to_gcs(self, dry_run=False, skip_existing=True,
                                   require_explicit_files: Optional[bool] = None):
        """Splits self.file_extension files stored in a Google Cloud Bucket directory, saves the results to another bucket directory.

        Method that processes splitter results and splits self.file_extension files from Google Cloud Storage. Currently,
        this method can only handle .pdf files. An error will be raised if it is used with another file type.

        Args:
            dry_run: If True, only simulate without uploading
            skip_existing: If True, skip files that have already been processed
            require_explicit_files: If True (or if self.require_explicit_files is True when this is None), raises a
                ValueError unless self.files_to_run is a non-empty list of filenames.

        Returns:
            stats (dict): Dictionary with statistics about the results. It has the following keys: 'total_json_files',
                stores the total number of .json files in self.local_out_dir; 'successful_splits', stores the number
                of successful document splits; 'failed_splits', stores the number of failed document splits;
                'skipping_existing', stores the number of documents skipped because they had already been processed;
                'total_input_files', stores the total number of input files; 'total_output_files', stores the total number
                of output files; 'missing_files', stores a list of the pathways to self.file_extension files that were not
                present; 'errors', stores a list of dictionaries with the keys 'file' and 'error' (name of a .json file
                that produced an error and the error message, respectively); 'document_type_counts', stores a dictionary
                where the keys are the document types in self.processor_labels and the values are the number of
                documents processed for that type; and 'files_processed', stores a list of the base file names that were
                processed.
        """
        if self.log_extra_run_messages:
            logging.info(f'{self.msg_start} beginning the split_docs_from_gcs_to_gcs() method...')

        if self.file_extension != '.pdf':
            err_msg = ''.join([
                f'{self.msg_start} there was an error during the method split_docs_from_gcs_to_gcs(). Currently, ',
                'that method is only able to split .pdf documents, but the file_extension was given as ',
                f'{self.file_extension}. The method must be updated to handle other file types. The run will ',
                'not continue.'])
            raise ValueError(err_msg)

        enforce_explicit_files = (
            self.require_explicit_files if require_explicit_files is None else bool(require_explicit_files)
        )
        valid_files_to_run = (
            [f.strip() for f in self.files_to_run if isinstance(f, str) and f.strip()]
            if isinstance(self.files_to_run, list)
            else []
        )
        if enforce_explicit_files and not valid_files_to_run:
            err_msg = ''.join([
                f'{self.msg_start} require_explicit_files is True, but files_to_run was not provided as a ',
                f'non-empty list of filenames (got: {self.files_to_run}). Refusing to split all files in ',
                f'{self.local_out_dir}.'])
            logging.error(err_msg)
            raise ValueError(err_msg)

        storage_client = storage.Client()
        bucket = storage_client.bucket(self.bucket_name)

        # Get already processed files if skip_existing is True
        already_processed = set()
        if skip_existing and not dry_run:
            already_processed = self.get_already_processed_files_in_bucket()

        local_out_dir = self.local_out_dir

        # Collect all JSON files from splitter results
        results_dir = Path(local_out_dir)

        all_json_files = list(results_dir.rglob('*.json'))

        logging.info(f"Found {len(all_json_files)} JSON splitter result files")

        if valid_files_to_run:
            target_stems = {Path(f).stem for f in valid_files_to_run}
            target_names = {Path(f).name for f in valid_files_to_run}
            all_json_files = [
                f for f in all_json_files
                if f.stem in target_stems or f"{f.stem}{self.file_extension}" in target_names
            ]
            logging.info(
                f"Filtered JSON splitter result files using files_to_run ({valid_files_to_run}): "
                f"{len(all_json_files)} matching file(s)"
            )

        # Filter out already processed files
        if skip_existing and not dry_run:
            json_files = [f for f in all_json_files if f.stem not in already_processed]
            skipped_count = len(all_json_files) - len(json_files)
            logging.info(f"Skipping {skipped_count} already processed files")
            logging.info(f"Processing {len(json_files)} remaining files\n")
        else:
            json_files = all_json_files
            skipped_count = 0

        # Statistics tracking
        stats = {
            'total_json_files': len(all_json_files),
            'successful_splits': 0,
            'failed_splits': 0,
            'skipped_existing': skipped_count,
            'total_input_files': 0,
            'total_output_files': 0,
            'missing_files': [],
            'errors': [],
            'document_type_counts': defaultdict(int),
            'files_processed': [],
        }

        # Process each JSON file
        for json_path in tqdm(json_files, desc=f"Processing {self.file_extension} Files"):
            doc_data = None
            reader = None

            try:
                # The filename matches the JSON filename exactly (minus .json extension)
                original_filename_base = json_path.stem

                # Construct the original file path in GCS
                if self.prev_processor_name is None or self.label_from_prev_processor is None:
                    # Splitting documents that have never been split
                    if self.group_name:
                        original_doc_gcs_path = f"{self.bucket_input_dir}/{self.group_name}/{original_filename_base}{self.file_extension}"
                    else:
                        original_doc_gcs_path = f"{self.bucket_input_dir}/{original_filename_base}{self.file_extension}"
                else:
                    # Splitting documents that have already been split
                    if self.group_name:
                        original_doc_gcs_path = f"{self.bucket_output_dir}/{self.group_name}/{self.prev_processor_name}/{self.label_from_prev_processor}/{original_filename_base}{self.file_extension}"
                    else:
                        original_doc_gcs_path = f"{self.bucket_output_dir}/{self.prev_processor_name}/{self.label_from_prev_processor}/{original_filename_base}{self.file_extension}"

                # Load splitter results
                with open(json_path, 'r') as f:
                    splitter_results = json.load(f)

                # Download the original file from GCS into memory
                blob = bucket.blob(original_doc_gcs_path)

                if not blob.exists() and PROCESSING_STATS_FILE_NAME not in original_doc_gcs_path:
                    stats['missing_files'].append(original_doc_gcs_path)
                    stats['failed_splits'] += 1
                    continue

                elif PROCESSING_STATS_FILE_NAME in original_doc_gcs_path:
                    # Do not attempt to process the stats .json file
                    continue

                # Download the document to BytesIO
                doc_data = BytesIO()
                blob.download_to_file(doc_data)
                doc_data.seek(0)

                # Read the document
                reader = PdfReader(doc_data, strict=False)

                stats['total_input_files'] += 1

                # Track document types for this document
                doc_type_counter = defaultdict(int)

                # Process each document section in the splitter results
                for doc_info in splitter_results.values():
                    doc_type = doc_info['type']
                    start_page = doc_info['start_page']
                    end_page = doc_info['end_page']

                    # Increment counter for this document type
                    doc_type_counter[doc_type] += 1
                    occurrence_num = doc_type_counter[doc_type]

                    # Track global document type counts
                    stats['document_type_counts'][doc_type] += 1

                    # Create a new file with the specified pages
                    writer = PdfWriter()
                    for page_num in range(start_page, end_page + 1):
                        if page_num < len(reader.pages):
                            writer.add_page(reader.pages[page_num])

                    # Generate output filename
                    output_filename = f"{original_filename_base}_{doc_type}_{occurrence_num:04d}{self.file_extension}"
                    if self.group_name:
                        output_gcs_path = f"{self.bucket_output_dir}/{self.group_name}/{self.processor_name}/{doc_type}/{output_filename}"
                    else:
                        output_gcs_path = f"{self.bucket_output_dir}/{self.processor_name}/{doc_type}/{output_filename}"

                    # Write to BytesIO
                    output_doc = BytesIO()
                    writer.write(output_doc)
                    output_doc.seek(0)

                    # Upload to GCS (unless dry run)
                    if not dry_run:
                        output_blob = bucket.blob(output_gcs_path)
                        output_blob.upload_from_file(output_doc, content_type='application/pdf')

                    # Close the output BytesIO to free memory
                    output_doc.close()

                    stats['total_output_files'] += 1

                stats['successful_splits'] += 1
                stats['files_processed'].append(original_filename_base)

            except Exception as e:
                stats['failed_splits'] += 1
                stats['errors'].append({
                    'file': json_path.name,
                    'error': str(e)
                })

                err_msg = ''.join([
                    f"{self.msg_start} during the method split_docs_from_gcs_to_gcs(), there was an error while ', "
                    f"processing {json_path.name}: {e}"])
                logging.error(err_msg)

            finally:
                # Explicit cleanup to free memory
                if doc_data:
                    doc_data.close()
                reader = None

                # Force garbage collection every 100 files
                if stats['total_input_files'] % 100 == 0:
                    gc.collect()

        return stats

    @staticmethod
    def log_stats(stats, title="Processing Statistics", file_extension='.pdf'):
        """Logs statistics of the results from split_docs_from_gcs_to_gcs().

        Method that logs information in the stats file produced by the method split_docs_from_gcs_to_gcs().

        Args:
            stats (dict): Dictionary with statistics about the results of split_docs_from_gcs_to_gcs(). It has the
                following keys: 'total_json_files', stores the total number of .json files in self.local_out_dir;
                'successful_splits', stores the number of successful document splits; 'failed_splits', stores the number
                of failed document splits; 'skipping_existing', stores the number of documents skipped because they had
                already been processed; 'total_input_files', stores the total number of input files; 'total_output_files',
                stores the total number of output files; 'missing_files', stores a list of the pathways to
                self.file_extension files that were not present; 'errors', stores a list of dictionaries with the keys
                'file' and 'error' (name of a .json file that produced an error and the error message, respectively);
                'document_type_counts', stores a dictionary where the keys are the document types in self.processor_labels
                and the values are the number of documents processed for that type; and 'files_processed', stores a list
                of the base file names that were processed.

        Keyword Args:
            title (str): title string displayed at the top of the series of logged messages about the stats file.
            file_extension (str): File extension for the documents that were processed. Default value is '.pdf'.

        Returns:
            None
        """
        logging.info(f'Beginning the method log_stats()...')

        logging.info(f"{'=' * 70}")
        logging.info(f"{title:^70}")
        logging.info(f"{'=' * 70}\n")

        logging.info(f"Total JSON files found:             {stats['total_json_files']:>6,}")
        logging.info(f"Successfully processed:             {stats['successful_splits']:>6,}")
        logging.info(f"Skipped (already done):             {stats.get('skipped_existing', 0):>6,}")
        logging.info(f"Failed to process:                  {stats['failed_splits']:>6,}")
        logging.info(f"Total input {file_extension} files:             {stats['total_input_files']:>6,}")
        logging.info(f"Total output {file_extension} files:            {stats['total_output_files']:>6,}")
        logging.info(f"Missing {file_extension} files:                 {len(stats['missing_files']):>6,}")
        logging.info(f"Errors encountered:                 {len(stats['errors']):>6,}")

        if stats['document_type_counts']:
            logging.info(f"{'-' * 70}")
            logging.info("Document Type Breakdown:")
            logging.info(f"{'-' * 70}")
            for doc_type, count in sorted(stats['document_type_counts'].items()):
                logging.info(f"  {doc_type:<50} {count:>6,}")

        if stats['missing_files']:
            logging.info(f"\n{'-' * 70}")
            logging.info(f"Missing files (first 10):")
            logging.info(f"{'-' * 70}")
            for file_path in stats['missing_files'][:10]:
                logging.info(f"  {file_path}")
            if len(stats['missing_files']) > 10:
                logging.info(f"  ... and {len(stats['missing_files']) - 10} more")

        if stats['errors']:
            logging.info(f"\n{'-' * 70}")
            logging.info(f"Errors (first 10):")
            logging.info(f"{'-' * 70}")

            for error in stats['errors'][:10]:
                logging.info(f"  File: {error['file']}")
                logging.info(f"  Error: {error['error']}")

            if len(stats['errors']) > 10:
                logging.info(f"  ... and {len(stats['errors']) - 10} more errors")

        logging.info(f"{'=' * 70}\n")

    def split_documents(self, require_explicit_files: Optional[bool] = None):
        """Processes results from run_batch_process_documents(), uses them to split documents stored in Google Buckets.

        Method that runs a series of methods to process Document AI splitter results and split documents files stored in
        Google Cloud Storage.

        The workflow is: (1) List GCS Folders: Explore the bucket structure and file counts; (2) Split documents: Process
        local splitter JSON results to; (3) Download original documents from GCS; (4) Split them based on Document AI
        results; (5) Upload split documents back to GCS with organized naming; (6) Naming Convention; (7) Split documents are
        named: <original_name>_<doc_type>_<occurrence><extension> (where extension can be .pdf).

        Keyword Args:
            require_explicit_files (bool or None): If True (or if self.require_explicit_files is True when this is None),
                raises a ValueError unless self.files_to_run is a non-empty list of filenames.

        Returns:
            None
        """
        enforce_explicit_files = (
            self.require_explicit_files if require_explicit_files is None else bool(require_explicit_files)
        )
        if enforce_explicit_files:
            valid_files_to_run = (
                [f.strip() for f in self.files_to_run if isinstance(f, str) and f.strip()]
                if isinstance(self.files_to_run, list)
                else []
            )
            if not valid_files_to_run:
                err_msg = ''.join([
                    f'{self.msg_start} require_explicit_files is True, but files_to_run was not provided as a ',
                    f'non-empty list of filenames (got: {self.files_to_run}). Refusing to split all files in ',
                    f'{self.local_out_dir}.'])
                logging.error(err_msg)
                raise ValueError(err_msg)

        if self.prev_processor_name is None or self.label_from_prev_processor is None:
            # Splitting documents that have not been split yet
            self.bucket_input_dir = BUCKET_INPUT_DIR_RUN_PROC_PREP if self.use_preprocessed_docs else BUCKET_INPUT_DIR_RUN_PROC_RAW
        else:
            # Splitting documents that have already been split
            self.bucket_input_dir = BUCKET_INPUT_DIR_SPLIT_DOCS

        self.bucket_output_dir = BUCKET_OUTPUT_DIR_SPLIT_DOCS

        if self.log_extra_run_messages:
            logging.info(f'{self.msg_start} beginning the method split_documents()...')

            if self.prev_processor_name is None or self.label_from_prev_processor is None:
                prefix = f'{self.bucket_input_dir}/{self.group_name}' if self.group_name else f'{self.bucket_input_dir}'
            else:
                prefix = f'{self.bucket_input_dir}/{self.group_name}/{self.prev_processor_name}/{self.label_from_prev_processor}' if self.group_name else f'{self.bucket_input_dir}/{self.prev_processor_name}/{self.label_from_prev_processor}'

            logging.info(f"Listing folders in gs://{self.bucket_name}/{prefix}...\n")

        folder_counts, total = self.list_folders_and_files()

        # Sort folders by name for better readability
        sorted_folders = sorted(folder_counts.items())

        if self.log_extra_run_messages:
            logging.info(f"{'Folder':<60} {'File Count':>10}")
            logging.info("=" * 72)

            for folder, count in sorted_folders:
                logging.info(f"{folder:<60} {count:>10,}")

            logging.info("=" * 72)
            logging.info(f"{'TOTAL':<60} {total:>10,}")

        # Quick check with sample files
        self.check_file_mapping(sample_size=10)    # Check first 10 files from each folder

        # Check ALL files (will take longer but still faster than processing)
        self.check_file_mapping(sample_size=None)  # Check everything

        # Check for duplicates
        duplicate_check = self.check_for_duplicates()

        # 3. Run Processing (Dry Run First)
        # Run the document splitting process
        # First do a dry run to check everything
        if self.log_extra_run_messages:
            logging.info("Running dry run to check configuration...")

        dry_run_stats = self.split_docs_from_gcs_to_gcs(
            dry_run=True,
            require_explicit_files=enforce_explicit_files,
        )

        # Display dry run statistics
        self.log_stats(dry_run_stats, "DRY RUN - No files uploaded", file_extension=self.file_extension)

        # Run the actual processing
        # Once you've reviewed the dry run results above and are satisfied, run the cell below to actually split and
        # upload the documents to Google Cloud Storage.
        logging.info("Running actual processing - uploading to GCS...")
        final_stats = self.split_docs_from_gcs_to_gcs(
            dry_run=False,
            require_explicit_files=enforce_explicit_files,
        )

        self.log_stats(final_stats, "FINAL STATISTICS", file_extension=self.file_extension)

        # Save statistics to JSON
        save_time = datetime.now()
        now = save_time.strftime('%Y-%m-%d_%H.%M.%S')
        file_name = f'{PROCESSING_STATS_FILE_NAME}_{now}.json'
        file_path = os.path.join(self.local_out_dir, file_name)

        with open(file_path, 'w') as f:
            # Convert defaultdict to regular dict for JSON serialization
            stats_to_save = dict(final_stats)
            stats_to_save['document_type_counts'] = dict(stats_to_save['document_type_counts'])
            json.dump(stats_to_save, f, indent=4)

        if self.log_extra_run_messages:
            logging.info(f"Completed the split_documents() method, statistics file saved to: {file_path}")

        # Reset the bucket_input_dir and bucket_output_dir
        self.bucket_input_dir = self.bucket_output_dir = None


def run_doc_processor(run_preprocessing=DEFAULT_KW_ARG_VALS['run_preprocessing'],
                      run_processors=DEFAULT_KW_ARG_VALS['run_processors'],
                      split_documents=DEFAULT_KW_ARG_VALS['split_documents']):
    """Demonstrates the use of the batch_process_documents_with_auto_batching() method of the GoogleDocumentProcessor class.

    Example demonstrating the use of the GoogleDocumentProcessor class.

    Keyword Args:
        run_preprocessing (bool): Specifies if the method preprocess_documents() should be used to run rectify_pdfs.py
            on the input documents in Original Documents and save them to Preprocessed Documents prior to running
            Document AI processors or splitting documents.
        run_processors (bool): Specifies if the method batch_process_documents_with_auto_batching() should be used.
            That method runs the Google Document AI processors on input documents, creating .json files specifying how
            the documents would be split. It does not actually split the documents, however, that functionality is
            performed with the split_documents() method. For a given set of documents, the split_documents() method
            cannot be run until the batch_process_documents_with_auto_batching() method has been run for those documents.
            Running the processors can be VERY expensive. The cost increases with the number of pages assessed.
        split_documents (bool): Specifies if the method split_documents() should be used. That method cannot be run for
            a given set of documents until the batch_process_documents_with_auto_batching() method has been run for
            those documents. The split_documents() method uses the .json files produced by batch_process_documents_with_auto_batching()
            method to split the documents.

    Returns:
        None
    """
    # The project_id is found by going to the welcome page for the Google Cloud project
    # (https://console.cloud.google.com/welcome?project=...) and clicking on "Dashboard" - the project ID
    # is shown under "Project number." There is also a "Project ID" shown - do not use that value for
    # this variable.
    project_id = '1095146523031'
    location = 'us'

    # TODO - add the name of your credentials .json file! It should be located in the same directory as this file.
    credential_path = './INSERT_NAME.json'

    if 'INSERT_NAME' in credential_path or '.json' not in credential_path:
        err_msg = 'Update credential_path to reflect your credentials file. The function run_doc_processor() will not proceed.'
        raise ValueError(err_msg)

    # Name of the first directory in the Google bucket ('gs://bucket_name/...') that will be used. Meant to correspond
    # with the name of the organization providing the documents.
    bucket_name = 'newts'

    # Document groups defined by the organization. These document groups should be the names of directories present
    # in the Google bucket directory gs://BUCKET_NAME/Original Documents/. For example, the documents for the group
    # name GROUP_A would be located in gs://BUCKET_NAME/Original Documents/GROUP_A.
    group_names = [
        # 'Meadville Files May 6 2025',
        # 'Meadville On-Site Data Collection',
        'SW PA DEP Visit July 2025_Pittsburgh',
    ]

    # The keys are the group names, the values are either None (run all files in the input directory) or a list of
    # file names to run for that group (file name and extension, not the whole pathway - the whole pathway is added
    # below).
    files_to_run_dict = {
        'Meadville Files May 6 2025': None,
        'Meadville On-Site Data Collection': None,    # Example of how specific files would be given for a particular group:
        'SW PA DEP Visit July 2025_Pittsburgh': None, # ['20250722131209459_LabAnalysisResults_2_Mountain_Research_1.pdf', '20250722131415465_LabAnalysisResults_2_Mountain_Research_1.pdf'],
    }

    # The keys are the group names, the values are either None (run all files in the input directory) or a list of
    # file names to skip over for that group (file name and extension, not the whole pathway - the whole pathway is added
    # below).
    files_to_skip_dict = {
        'Meadville Files May 6 2025': None,
        'Meadville On-Site Data Collection': None,
        'SW PA DEP Visit July 2025_Pittsburgh': None,
    }

    # If this is True, .json files saved to the local_out_dir will be used to add to the files_to_skip - prevents
    # files from being rerun (as long as they were run on the computer currently being used).
    update_files_to_skip_by_local = True

    # If this is True, documents of the type file_extension (defined above) present in the Google bucket output directory
    # (f'gs://{bucket_output_dir}/{group_name}/{processor_name}') will be added to the files_to_skip list - prevents files
    # from being rerun. If update_files_to_skip_by_local and update_files_to_skip_by_cloud are set to False, all files
    # will be rerun. Running Google processors can be very expensive!
    update_files_to_skip_by_cloud = True

    # If the input documents were not produced by previous splitting runs, this keywoprd argument specifies if those
    # documents are the original, unmodified docuements (False) or if they have been processed for improved performance
    # (True). Such processing can include changing a vector image to a rasterized image, rotating the image to allow for
    # horizontal text (helps with text extraction), and adjustments to image contrast.
    use_preprocessed_docs = False

    # The processor_type can be 'splitter', 'classifier', 'extractor', or a more specific name included in one
    # of these global variables: SPLITTER_PROCESSOR_TYPES, CLASSIFIER_PROCESSOR_TYPES, EXTRACTOR_PROCESSOR_TYPES
    processor_type = 'splitter'

    processor_type_recognized = False
    for proc_types in [SPLITTER_PROCESSOR_TYPES, CLASSIFIER_PROCESSOR_TYPES, EXTRACTOR_PROCESSOR_TYPES]:
        if processor_type in proc_types:
            processor_type_recognized = True

    if not processor_type_recognized:
        err_msg = f'The processor_type provided ("{processor_type}") was not one of the expected values. Check your input.'
        raise ValueError(err_msg)

    # Name of the processor being used
    processor_name = 'Mountain_Research_Splitter'

    # The processor_id and processor_version_id are found by going to the welcome page for the Google Cloud project,
    # searching for "document ai," selecting the Document AI page, going to "My processors" (on the left), and
    # choosing the processor from the list. The next page shows the processor ID under "Basic information." If you
    # click on "Deploy & use" on the left, the version ID is shown there.
    processor_id = 'a56094fcfbe0e91c'
    processor_version_id = 'a5231a1b6281c93'

    # If split_documents is True, processor_labels must be given as a list of string values - the names of the
    # labels used by the current processor. If split_documents is False, then processor_labels can be given as None.
    processor_labels = ['Analytical_Report_Details', 'Analytical_Report_Summary']  # None

    # If a processor is being run on results from a previous processor run (prev_processor_name), it always takes its
    # inputs from a certain folder (label_from_prev_processor) under the "Split Documents" directory. If the current
    # processor is not using the results from a previous processor, both prev_processor_name and label_from_prev_processor
    # should be set to None - then, the inputs will be taken from either the "Original Documents" or "Preprocessed Documents"
    # directories (depending on use_preprocessed_docs - e.g., 'gs://bucket_name/Original Documents/group_name'). The
    # first approach (using prev_processor_name and label_from_prev_processor) is for cases where there are multiple
    # splitters used. For example, one splitter might separate documents by form type. Another splitter might separate
    # those forms based on the company / organization completing the forms. And another classifier might split those
    # results based on the exact versions of those forms for each company / organization.
    prev_processor_name = 'NEWTS_Company_Splitter' # None
    label_from_prev_processor = 'Mountain_Research' # None

    # Used in google.cloud.documentai.DocumentOutputConfig.GcsOutputConfig().
    field_mask = 'text,entities,pages.pageNumber'

    # Document batch size for the method batch_process_documents_with_auto_batching(), which is used when run_processors
    # is True.
    max_batch_size = 5000

    # File extension for the documents being processed. Currently, split_documents() can only handle PDFs. Included so
    # that file extensions are not hard coded into GoogleDocumentProcessor. Once split_documents() is updated to handle
    # other document types, this value can be changed.
    file_extension = '.pdf'

    # Specifies if the processor should be deactivated after batch_process_documents_with_auto_batching() or
    # split_documents(). Activating a processor takes several minutes, so deactivating and activiating it between each
    # run is inefficient.
    deactivate_processor = False

    if group_names is None or len(group_names) == 0:
        group_names = [None]

    # Process the document groups.
    for i, group_name in enumerate(group_names):
        if i == len(group_names) - 1:
            deactivate_processor = True

        files_to_run = None
        if group_name in files_to_run_dict.keys():
            files_to_run = files_to_run_dict[group_name]

        files_to_skip = None
        if group_name in files_to_skip_dict.keys():
            files_to_skip = files_to_skip_dict[group_name]

        # Will be set relative to the output directory in the directory containing google_document_processor.py
        # (os.path.join(os.getcwd(), 'output').
        if group_name:
            local_out_dir = os.path.join(bucket_name, processor_name, group_name)
        else:
            local_out_dir = os.path.join(bucket_name, processor_name)

        # Name of the object
        name = f'GoogleDocumentProcessor{i + 1}'

        # Create the GoogleDocumentProcessor
        doc_processor = GoogleDocumentProcessor(
            name, credential_path, project_id, bucket_name, processor_name, processor_id,
            processor_version_id, group_name, processor_type=processor_type, location=location,
            use_preprocessed_docs=use_preprocessed_docs, max_batch_size=max_batch_size, local_out_dir=local_out_dir,
            prev_processor_name=prev_processor_name, label_from_prev_processor=label_from_prev_processor,
            files_to_run=files_to_run, files_to_skip=files_to_skip, update_files_to_skip_by_local=update_files_to_skip_by_local,
            update_files_to_skip_by_cloud=update_files_to_skip_by_cloud, field_mask=field_mask, file_extension=file_extension,
            processor_labels=processor_labels)

        if run_preprocessing:
            doc_processor.preprocess_documents()

        if run_processors:
            # The batch_process_documents_with_auto_batching() method runs the processor on the input documents, which
            # is set by bucket_name, group_name, prev_processor_name, label_from_prev_processor, files_to_run, and
            # files_to_skip.
            doc_processor.batch_process_documents_with_auto_batching(deactivate_processor=deactivate_processor)

        if split_documents:
            # Uses the .json files produced by batch_process_documents_with_auto_batching() to actually split the
            # documents. Should only be run after batch_process_documents_with_auto_batching() has been run for the
            # documents being handled.
            doc_processor.split_documents()


def run_doc_processor_from_yaml(yaml_filename, run_preprocessing=DEFAULT_KW_ARG_VALS['run_preprocessing'],
                                run_processors=DEFAULT_KW_ARG_VALS['run_processors'],
                                split_documents=DEFAULT_KW_ARG_VALS['split_documents']):
    """Demonstrates the use of the batch_process_documents_with_auto_batching() method of the GoogleDocumentProcessor class.

    Example demonstrating the use of the GoogleDocumentProcessor class, with inputs provided from a .yaml file.

    Args:
        yaml_filename (str): Name of the .yaml file containing inputs for the GoogleDocumentProcessor.

    Keyword Args:
        run_preprocessing (bool): Specifies if the method preprocess_documents() should be used to run rectify_pdfs.py
            on the input documents in Original Documents and save them to Preprocessed Documents prior to running
            Document AI processors or splitting documents.
        run_processors (bool): Specifies if the method batch_process_documents_with_auto_batching() should be used.
            That method runs the Google Document AI processors on input documents, creating .json files specifying how
            the documents would be split. It does not actually split the documents, however, that functionality is
            performed with the split_documents() method. For a given set of documents, the split_documents() method
            cannot be run until the batch_process_documents_with_auto_batching() method has been run for those documents.
            Running the processors can be VERY expensive. The cost increases with the number of pages assessed.
        split_documents (bool): Specifies if the method split_documents() should be used. That method cannot be run for
            a given set of documents until the batch_process_documents_with_auto_batching() method has been run for
            those documents. The split_documents() method uses the .json files produced by batch_process_documents_with_auto_batching()
            method to split the documents.

    Returns:
        None
    """
    def read_yaml_file(yaml_filename):
        with open(yaml_filename, 'r') as yaml_cf:
            yaml_data = yaml.load(yaml_cf, Loader=yaml.SafeLoader)

        return yaml_data

    try:
        yaml_data = read_yaml_file(yaml_filename)
    except Exception as e:
        err_msg = ''.join([
            f'An error occurred while reading the input file ({yaml_filename}). ',
            'Such an error can occur if the file does not exist or if there are ',
            f'formatting issues in the file. Check your input. Error message: {e}'])
        logging.error(err_msg)
        raise ValueError(err_msg)

    # First level of keys in the input .yaml file
    user_inputs = INPUT_DICT_STRUCT.copy()

    try:
        user_inputs.update(yaml_data)
    except Exception as e:
        err_msg = ''.join([
            'An error occurred while attempting to retrieve inputs from the dictionary provided through ',
            f'the file ({yaml_filename}). Check your input. Error message: {e}'])
        logging.error(err_msg)
        raise ValueError(err_msg)

    for key, val in user_inputs.items():
        for key2, val2 in val.items():
            if isinstance(val2, dict):
                for key3, val3 in val2.items():
                    if isinstance(val3, str) and val3.strip().lower() == 'none':
                        # Needed for the files_to_run and files_to_skip dictionaries given in the .yaml file
                        user_inputs[key][key2][key3] = None

            elif isinstance(val2, str) and val2.strip().lower() == 'none':
                # Needed for the files_to_run and files_to_skip dictionaries given in the .yaml file
                user_inputs[key][key2] = None

    # Flatten the input dictionary
    user_inputs_flatten = {}
    for key1, val1 in user_inputs.items():
        for key2, val2 in val1.items():
            user_inputs_flatten[key2] = val2

    err_msg_start = 'There was an error while processing the inputs provided to the function run_doc_processor_from_yaml(). '

    # Extract the required inputs
    try:
        project_id = user_inputs_flatten.pop('project_id')
        credential_path = user_inputs_flatten.pop('credential_path')
        bucket_name = user_inputs_flatten.pop('bucket_name')
        group_names = user_inputs_flatten.pop('group_names')
        processor_name = user_inputs_flatten.pop('processor_name')
        processor_id = user_inputs_flatten.pop('processor_id')
        processor_version_id = user_inputs_flatten.pop('processor_version_id')
    except Exception as e:
        err_msg = ''.join([
            f'{err_msg_start} Inputs were given in the file {yaml_filename}. The function run_doc_processor_from_yaml() ',
            f'will not proceed. Error message: {e}'])
        raise KeyError(err_msg)

    if 'INSERT_NAME' in credential_path or '.json' not in credential_path:
        err_msg = ''.join([
            f'{err_msg_start} The credential_path input was given as {credential_path}, which is an invalid input. This ',
            'value must match the name of your credentials .json file. The function run_doc_processor_from_yaml() ',
            'will not proceed.'])
        raise ValueError(err_msg)

    if group_names is None:
        group_names = [None]
    elif not isinstance(group_names, list):
        try:
            group_names = list(group_names)
        except TypeError as e:
            err_msg = ''.join([
                f'{err_msg_start} The group_names input must be given as a list or None, but it was given as "{group_names}" ',
                f'(type: {type(group_names)}). The function run_doc_processor_from_yaml() will not proceed. Error ',
                f'message: {e}'])
            raise TypeError(err_msg)

    # Normalize empty list or ['None'] to [None] so top-level folder is used
    cleaned_groups = [
        None if (g is None or (isinstance(g, str) and g.strip().lower() == 'none')) else g
        for g in group_names
    ]
    group_names = cleaned_groups if len(cleaned_groups) > 0 else [None]

    err_msg_format = ''.join([
        'During the function run_doc_processor_from_yaml(), the {} input was provided as {} (type: {}). This input ',
        'must be given as a dictionary with the group_names as the keys and file names (with extensions and in a list) ',
        'as the values. The default value of None will be used.'])

    files_to_run_dict = {}
    if 'files_to_run' in user_inputs_flatten.keys():
        files_to_run_dict = user_inputs_flatten.pop('files_to_run')

        if files_to_run_dict is None:
            files_to_run_dict = {}
        elif not isinstance(files_to_run_dict, dict):
            warning_msg = err_msg_format.format('files_to_run', files_to_run_dict, type(files_to_run_dict))
            logging.warning(warning_msg)
            files_to_run_dict = {}

    files_to_skip_dict = {}
    if 'files_to_skip' in user_inputs_flatten.keys():
        files_to_skip_dict = user_inputs_flatten.pop('files_to_skip')

        if files_to_skip_dict is None:
            files_to_skip_dict = {}
        elif not isinstance(files_to_skip_dict, dict):
            warning_msg = err_msg_format.format('files_to_skip', files_to_skip_dict, type(files_to_skip_dict))
            logging.warning(warning_msg)
            files_to_skip_dict = {}

    run_types = {
        'run_preprocessing': run_preprocessing,
        'run_processors': run_processors,
        'split_documents': split_documents,
    }

    for key in list(run_types.keys()):
        if key in user_inputs_flatten.keys():
            val = user_inputs_flatten.pop(key)
            if val is not None:
                run_types[key] = bool(val)

    # Specifies if the processor should be deactivated after batch_process_documents_with_auto_batching() or
    # split_documents(). Activating a processor takes several minutes, so deactivating and activiating it between each
    # run is inefficient.
    deactivate_processor = False

    # Process the document groups.
    for i, group_name in enumerate(group_names):
        if i == len(group_names) - 1:
            deactivate_processor = True

        # Will be set relative to the output directory in the directory containing google_document_processor.py
        if group_name:
            local_out_dir = os.path.join(bucket_name, processor_name, group_name)
        else:
            local_out_dir = os.path.join(bucket_name, processor_name)

        user_inputs_flatten['local_out_dir'] = local_out_dir

        user_inputs_flatten['files_to_run'] = files_to_run_dict.get(group_name, None)
        user_inputs_flatten['files_to_skip'] = files_to_skip_dict.get(group_name, None)

        # Name of the object
        name = f'GoogleDocumentProcessor{i + 1}'

        # Create the GoogleDocumentProcessor
        doc_processor = GoogleDocumentProcessor(
            name, credential_path, project_id, bucket_name, processor_name, processor_id, processor_version_id,
            group_name, **user_inputs_flatten)

        if run_types['run_preprocessing']:
            doc_processor.preprocess_documents()

        if run_types['run_processors']:
            # The batch_process_documents_with_auto_batching() method runs the processor on the input documents, which
            # is set by bucket_name, group_name, prev_processor_name, label_from_prev_processor, files_to_run, and
            # files_to_skip.
            doc_processor.batch_process_documents_with_auto_batching(deactivate_processor=deactivate_processor)

        if run_types['split_documents']:
            # Uses the .json files produced by batch_process_documents_with_auto_batching() to actually split the
            # documents. Should only be run after batch_process_documents_with_auto_batching() has been run for the
            # documents being handled.
            doc_processor.split_documents()


def main(argv=None):
    """CLI entry point for running GoogleDocumentProcessor from YAML or defaults."""
    # If the keyword argument run_processors is True, run_doc_processor() uses the _()
    # method to run Google Document AI processors. The processors produce files on the local computer and on the Google
    # bucket used. Those files specify how the documents can be split. That method does not actually perform the splitting,
    # however. If the keyword argument split_documents is True, run_doc_processor() uses the method split_documents() to
    # split the documents. Specifically, split_documents() uses the output of batch_process_documents_with_auto_batching()
    # (instructions for how the documents can be split) to split the documents.
    # TODO Currently, split_documents() only works with PDFs.

    # Inputs
    use_yaml = True

    use_global_defaults = True

    if use_global_defaults:
        # If the .yaml file includes keys for run_preprocessing, run_processors, and split_documents under the
        # run_options key, those inputs will override these values.
        yaml_filename = DEFAULT_KW_ARG_VALS['yaml_filename']
        run_preprocessing = DEFAULT_KW_ARG_VALS['run_preprocessing']
        run_processors = DEFAULT_KW_ARG_VALS['run_processors']
        split_documents = DEFAULT_KW_ARG_VALS['split_documents']
    else:
        # If running these functions from an IDE (and not the command line), this approach is presented here so the user
        # can more easily set up a run without changing the global variables. Just set use_global_defaults to False and
        # then modify these values.
        yaml_filename = 'inputs_google_document_processor.yaml'
        run_preprocessing = False
        run_processors = True
        split_documents = False

    # The following line creates a parser to parse arguments from the command line to the code.
    parser = argparse.ArgumentParser(description='YAML input file reader')

    # Parameter file sets the control file to read in.
    parser.add_argument('--file', type=str, dest='yaml_filename',
                        default=yaml_filename, help='YAML Input File for the GoogleDocumentProcessor')

    parser.add_argument('--run_preprocessing', type=bool, dest='run_preprocessing',
                        default=run_preprocessing, help='Run PDF Preprocessing (rectify_pdfs.py) Prior to Processing/Splitting')

    parser.add_argument('--run_processors', type=bool, dest='run_processors',
                        default=run_processors, help='Run Google Document Processors to Produce Splitting Instructions')

    parser.add_argument('--split_documents', type=bool, dest='split_documents',
                        default=split_documents, help='Use Splitting Instructions To Split The Documents')

    args = parser.parse_args(argv)

    if use_yaml:
        run_doc_processor_from_yaml(
            args.yaml_filename,
            run_preprocessing=args.run_preprocessing,
            run_processors=args.run_processors,
            split_documents=args.split_documents,
        )
    else:
        run_doc_processor(
            run_preprocessing=args.run_preprocessing,
            run_processors=args.run_processors,
            split_documents=args.split_documents,
        )


if __name__ == "__main__":
    __spec__ = None
    main()

