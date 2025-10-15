from typing import Dict


def get_signature(dataobject: Dict) -> str:
    import hashlib
    return hashlib.md5(str(list(dataobject.items())).encode()).hexdigest()


