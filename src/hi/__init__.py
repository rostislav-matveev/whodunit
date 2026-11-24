################################################################################
### Setup logging
PROJECT_NAME = "Whodunit"

import logging 
_logFormatter = logging.Formatter( "[%(levelname)-1.1s]:"
                                   "%(name)-6.6s:"
                                   "%(funcName)-10.10s:"
                                   "%(relativeCreated)-5d: "
                                   "%(message)s" )


#logfile = Path(datetime.now().strftime("%y.%m.%d-%H:%M") + ".log")
#fileHandler = logging.FileHandler(logfile,mode="a",delay=True)    
#fileHandler.setFormatter(_logFormatter)
    
_rootlogger = logging.getLogger()
### If running many times in an interactive shell
### multiple handlers get registered.
### We only register a handler if none is already registered 
if not _rootlogger.handlers:
    _consoleHandler = logging.StreamHandler()
    _consoleHandler.setFormatter(_logFormatter)
    _rootlogger.addHandler(_consoleHandler)
    
    # rootlogger.addHandler(fileHandler)


_msg = logging.getLogger(PROJECT_NAME)
_msg.setLevel(logging.INFO)





def main() -> None:
    from .agent.console import main as console   # slow imports, only when run
    console()
