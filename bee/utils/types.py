class NamedDict(dict):
    """A dictionary that allows dot-notation attribute access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(
                f"'NamedDict' object has no attribute '{key}'"
            ) from None

    def __setattr__(self, key, value):
        self[key] = value

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, dict):
            return cls({
                key: cls.from_dict(value)
                for key, value in data.items()
            })
        if isinstance(data, list):
            return [cls.from_dict(item) for item in data]
        if isinstance(data, tuple):
            return tuple(cls.from_dict(item) for item in data)

        return data
