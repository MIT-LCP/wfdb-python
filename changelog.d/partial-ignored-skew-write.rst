Reject writing a shortened ``ignore_skew=True`` read with nonzero skew when
the selected arrays lack tail samples needed to preserve aligned values.
The check runs before creating files and applies to both record write APIs.
