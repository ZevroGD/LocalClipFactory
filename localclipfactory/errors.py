class LCFError(Exception):
    """Base class; message is safe to show to the user."""

class ToolMissing(LCFError): pass
class VideoUnavailable(LCFError): pass
class DownloadError(LCFError): pass
class MediaError(LCFError): pass
class ConfigError(LCFError): pass
class Cancelled(LCFError): pass
