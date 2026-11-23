################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### get OPENROUTER_API_KEY
import os 
from pathlib import Path 
import dotenv 
dotenv.load_dotenv()

### get the API key
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')
if OPENROUTER_API_KEY is None:
    _msg.error('API key is missing.')
    ### May be ask the user to supply the key?
    raise ValueError('API key is missing.')

__all__.append("OPENROUTER_API_KEY")

################################################################################
### Other constants for models access
OPENROUTER_URL = "https://openrouter.ai/api/v1/"
__all__.append("OPENROUTER_URL")


################################################################################
### Fixed keys dict with key or attribute access and defaults
### 
class _FixedKeysDictBase(dict):
    """Defines the base class for a dictionary with fixed set of keys.
    For each key there is a default value and a cast which is used
    when value is assigned. Keys must be identifier strings and access/asignment
    can use either dict syntax, d[key], or attribute syntax d.key.
    The bool(...) cast is autamtically replaced by cls._smart_bool(...),
    which works like bool() except returning False on strings that semantically
    mean false. Casts are not applied when assignin None value.
    
    Derived classes are defined as follows

    class derived(_FixedKeysDictBase):
        defaults = (
           ("key1", default1[, cast1]),
           ...
           )

    If cast is not given it is derived from the type of the default value.
    If default value is None, then no casts are applied for the corresponding
    key.
    """
    __slots__ = ()

    defaults = () ### list of triples or pairs ( (key, default_value[, cast]),...)
    _defaults = dict()
    _casts = dict()
    _no_strings = {"false", "no", "off", "0"}
    
    @classmethod
    def _pass_through(cls, x):
        "Return argument unchanged"
        return x

    @classmethod
    def _smart_bool(cls, val):
        "Return False on strings meaning 'false', bool on everything else"
        if ( isinstance(val,str) and
             val.lower().strip() in cls._no_strings ):
            return False
        return bool(val)
    
    @classmethod
    def _cast(cls,key,value):
        "Apply cast corresponding to the key, but only to not None values"
        if value is None:
            return None
        return cls._casts[key](value)
    
    ### Create cls._defaults and cls._casts from cls.defaults
    ### Every derived class has 'enabled' key with bool value and cast,
    ### cls.defaults may overrule it
    def __init_subclass__(cls):
        if not  ( isinstance(getattr(cls,"_defaults",None),dict) and
                  isinstance(getattr(cls,"_casts",None),dict) and
                  cls._defaults.keys() == cls._casts.keys() and
                  'enabled' in cls._defaults ):
            _msg.warning( f"Something wrong with {cls.__name__}._defaults "
                          f"or {cls.__name__}._casts. Reinitialize both")
            cls._defaults = {'enabled': True}
            cls._casts = {'enabled': cls._smart_bool}
        else:
            cls._defaults = cls._defaults.copy()
            cls._casts = cls._casts.copy()
            
        for d in cls.defaults:
            if len(d) not in {2,3}:
                raise TypeError('Expected a pair (key, default_value) or '
                                ' a triple (key, default_value, cast).')
            key = str(d[0])
            if not key.isidentifier():
                raise KeyError('keys must be identifier strings')
            value = d[1]
            try:
                cast = d[2]
                if cast is None:
                    cast = cls._pass_through
            except IndexError:
                ### cast is not given
                cast = type(value) if value is not None else cls._pass_through

            cast = cls._smart_bool if cast is bool else cast
            cls._casts[key] = cast
            cls._defaults[key] = cls._cast(key,value)

    def __init__(self,*args,**kwargs):
        if len(args) > 1:
            raise TypeError("At most one positional argument is allowed")

        ### fill with defaults and update
        self.reset()
        self.update(*args,**kwargs)

    
    def __getattr__(self, name):
        if name not in self._defaults.keys():
            raise AttributeError(f"Unknown attribute {name!r}")
        return self[name]

    def __setattr__(self, name, value):
        if name not in self._defaults.keys():
            raise AttributeError(f"Unknown attribute {name!r}")
        self[name] = value

    def __setitem__(self, key, value):
        if key not in self._defaults.keys():
            raise KeyError(f"unknown key: {key!r}")
        
        super().__setitem__(key, self._cast(key,value) )

    def __bool__(self):
        return super().__getitem__('enabled')
    
    def reset(self):
        "reset all values to defaults"
        for key, value in self._defaults.items():
            ### make sure to apply casts so that a copy is created
            super().__setitem__(key,self._cast(key,value))
            
    def update(self, other=(), /, **kwargs):
        "Check for unknown keys and update"
        ### Do all the check before updating for atomic behaviour
        tmpdict = dict(other, **kwargs)
        unknown = tmpdict.keys() - self._defaults.keys()
        if unknown:
            raise KeyError(f"unknown keys: {unknown}")
        tmpdict = { k: self._cast(k,v) for k,v in tmpdict.items() } 
        
        super().update(tmpdict)

    def copy(self):
        return type(self)(self)

    @classmethod
    def fromkeys(cls,keys,value=None):
        return cls(dict.fromkeys(keys,value))

    def setdefault(self,key,default=None):
        ### the set of keys is fixed, no need for default
        return self[key]

    def __or__(self,other):
        together = super().__or__(other)
        return type(self)(together)

    def __ior__(self,other):
        self.update(other)
        return self
    
    def __ror__(self,other):
        together = super().__ror__(other)
        return type(self)(together) 
   
    def _bad_op(self,*args,**kwargs):
        raise KeyError("Keys cannot be deleted")

    def __delattr__(self,attr):
        raise AttributeError("Attributes cannot be deleted")
    
    __delitem__ = _bad_op
    clear       = _bad_op
    pop         = _bad_op
    popitem     = _bad_op

    def __repr__(self):
        params = [ f"{key}={val!r}" for key, val in self.items() ]
        params = ", ".join(params)
        return f"{type(self).__name__}({params})" 

    __str__ = __repr__

### 'enabled' key inherited by all derived classes.
### Set here, since _smart_bool is not callable inside the class body
_FixedKeysDictBase._defaults = {'enabled': True}
_FixedKeysDictBase._casts = {'enabled': _FixedKeysDictBase._smart_bool}

def _list_of(cls):
    "Return a cast converting an iterable of mappings to a list of cls"
    def cast(items):
        return [cls(item) for item in items]
    cast.__name__ = f"list_of_{cls.__name__}"
    return cast

################################################################################
### Parts of the model record.
### Optional values default to None, meaning 'not given by openrouter'

class Links(_FixedKeysDictBase):
    defaults = (
        ('details', ''),
        )

class Architecture(_FixedKeysDictBase):
    defaults = (
        ('modality', ''),
        ('input_modalities', list() ),
        ('output_modalities', list() ),
        ('tokenizer', ''),
        ('instruct_type', None, str),
        )

from decimal import Decimal

def _cents_per_mtok(price):
    """Convert an openrouter price string, USD per token, to float cents
    per million tokens. Numbers are taken as already converted, so that
    the cast can be reapplied, e.g. by copy() and reset()."""
    if isinstance(price, str):
        return float(Decimal(price) * 100_000_000)
    return float(price)

class PricingOverride(_FixedKeysDictBase):
    """Prices applied from min_prompt_tokens on.
    Prices are floats in cents per million tokens, see Pricing."""
    defaults = (
        ('min_prompt_tokens', 0),
        ('prompt', None, _cents_per_mtok),
        ('completion', None, _cents_per_mtok),
        ('input_cache_read', None, _cents_per_mtok),
        ('input_cache_write', None, _cents_per_mtok),
        )

class Pricing(_FixedKeysDictBase):
    """Model prices as floats in cents per million tokens.

    Openrouter gives prices as strings in USD per token, e.g. '0.000001';
    the cast multiplies them by 10**8, so that one becomes 100.0.
    Assigning a string converts it from USD per token, while assigning
    a number stores it as is, i.e. it must already be in cents per million
    tokens. None means the price is not given.

    web_search is charged per request and image (input) per image, so
    for them the unit is cents per million requests or images.
    """
    defaults = (
        ('prompt', None, _cents_per_mtok),
        ('completion', None, _cents_per_mtok),
        ('web_search', None, _cents_per_mtok),
        ('input_cache_read', None, _cents_per_mtok),
        ('input_cache_write', None, _cents_per_mtok),
        ('input_cache_write_1h', None, _cents_per_mtok),
        ('image', None, _cents_per_mtok),
        ('image_output', None, _cents_per_mtok),
        ('audio', None, _cents_per_mtok),
        ('audio_output', None, _cents_per_mtok),
        ('input_audio_cache', None, _cents_per_mtok),
        ('internal_reasoning', None, _cents_per_mtok),
        ('overrides', list(), _list_of(PricingOverride) ),
        )

class TopProvider(_FixedKeysDictBase):
    defaults = (
        ('context_length', 0),
        ('max_completion_tokens', None, int),
        ('is_moderated', False),
        )

class DefaultParameters(_FixedKeysDictBase):
    defaults = (
        ('temperature', None, float),
        ('top_p', None, float),
        ('top_k', None, int),
        ('frequency_penalty', None, float),
        ('presence_penalty', None, float),
        ('repetition_penalty', None, float),
        )

class Reasoning(_FixedKeysDictBase):
    defaults = (
        ('mandatory', False),
        ('default_enabled', None, bool),
        ('supported_efforts', list() ),
        ('default_effort', None, str),
        )

class Model(_FixedKeysDictBase):
    defaults = (
        ('canonical_slug', ''),
        ('name', '' ),
        ('links', Links() ),
        ('architecture', Architecture() ),
        ('supported_parameters', list() ),
        ('per_request_limits', None ),
        ('context_length', 0 ),
        ('object', None ),
        ('description', '' ),
        ('expiration_date', '' ),
        ('knowledge_cutoff', '' ),
        ('supported_voices', list() ),
        ('shutdown_date', None ),
        ('pricing', Pricing() ),
        ('id', '' ),
        ('top_provider', TopProvider() ),
        ('reasoning', None, Reasoning ), ### None: the model does not reason
        ('owned_by', '' ),
        ('created', 0 ),
        ('hugging_face_id', '' ),
        ('default_parameters', DefaultParameters() ),
        ('endpoints', list() )
        )

__all__ += ["Links", "Architecture", "PricingOverride", "Pricing", "TopProvider",
            "DefaultParameters", "Reasoning", "Model"]

################################################################################
### Project paths, independent of the current directory
PROJECT_DIR = Path(__file__).resolve().parents[2] # src/project/models.py -> project root
MODELS_FILE = PROJECT_DIR / "models.json"

__all__ += ["PROJECT_DIR", "MODELS_FILE"]

################################################################################
### Models
import json as json
import urllib.request as _request

### In case TC changes the list.
def _get_allowed_models():
    """Write MODELS_FILE with the models allowed for OPENROUTER_API_KEY
    by the openrouter guardrails, as {short name: model record}"""
    req = _request.Request(
        OPENROUTER_URL + "models/user",
        headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"})
    with _request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)['data']
    ### short name: id without the provider, e.g. "openai/gpt-5-mini" -> "gpt-5-mini"
    models = { m['id'].split('/')[-1]: m for m in data }
    MODELS_FILE.write_text(json.dumps(models, ensure_ascii=False, indent=4) + "\n",
                           encoding="utf-8")
    _msg.info(f"Saved {len(models)} allowed models to {MODELS_FILE}")

### Ti filter out models not suitable for chat
def is_chat_model(model):
    "True on text-only output and not a batch endpoint"
    return ( model.architecture.get('output_modalities') == ['text'] and
             not model.id.endswith(':batch') )

__all__.append("is_chat_model")

if not MODELS_FILE.exists():
    _get_allowed_models()

with MODELS_FILE.open('r', encoding = "utf-8") as fd:
    Models = json.load(fd)

Models = { k: Model(v) for k, v in Models.items() }

### TODO: Choose from the list somehow, instead of the literal
from .static import OPERATIVE_MODEL as DEFAULT_MODEL

### reasoning efforts accepted by openrouter, None: don't send any
REASONING_LEVELS = [None, "minimal", "low", "medium", "high", "xhigh"]

### temperature range accepted by openrouter
MIN_TEMPERATURE, MAX_TEMPERATURE = 0.0, 2.0

__all__ += ["Models", "DEFAULT_MODEL", "REASONING_LEVELS",
            "MIN_TEMPERATURE", "MAX_TEMPERATURE" ]

