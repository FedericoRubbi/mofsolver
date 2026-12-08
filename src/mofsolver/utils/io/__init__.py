# __init__.py
"""Files: record stores, JSON lines, candidate and result files, atomic saves.

    atomic_save     torch.save to a temporary file first, so that an interrupted save leaves the previous file intact
    candidate_file  Candidate files candidates/<dataset>_<panel>/<method>__<stage>.jsonl.gz
    json_lines      Files of one JSON object per line, gzip-compressed when the name ends in .gz
    record_store    Records of one dataset split: an LMDB with key 4-byte big-endian index and value gzip(pickle(dict))
    record_writer   Writes records in the format of RecordStore
    result_files    Per-candidate result files of one method and stage under results/
"""
