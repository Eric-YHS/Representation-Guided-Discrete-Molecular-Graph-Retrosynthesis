# Minimal compatibility shim for deprecated stdlib module `imp`.
# Uni-RXN imports `imp` but does not use its APIs, so an empty stub
# keeps the code working on Python 3.12+ where `imp` was removed.
