"""Select an absolute request range for the split Tungsten image."""


def validate_request_base(build, request_base):
    if "request_bases" not in build:
        if request_base is not None:
            raise ValueError("this image does not support a request base")
        return
    if (build["request_bases"] != [0, 16, 32, 48]
            or (build["replicas"], build["retained_depth"]) != (8, 2)):
        raise ValueError("unexpected split image contract")
    if type(request_base) is not int or request_base not in build["request_bases"]:
        raise ValueError("a supported request base is required for a split image")
