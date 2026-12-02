Validate per-channel lists before calculating record header defaults. Invalid
lists now give a clear type or channel-count error without leaving the record
partially defaulted; valid headers retain their existing output.
