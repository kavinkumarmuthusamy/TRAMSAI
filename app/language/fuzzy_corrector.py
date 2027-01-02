"""Domain-aware spelling, typo, and voice-mishear corrector for TRAMS fleet queries.

Runs deterministically in microseconds with zero cloud tokens while protecting:
- Vehicle plates (e.g. TN36AT4609, KL07AB1234, 22BH1234AA)
- Codes & IDs (e.g. JOB-0005, 5KA001, IMP-0003)
- Numbers, dates, currencies, URLs
- Proper nouns (brands, people, cities)
"""
from __future__ import annotations

from difflib import SequenceMatcher
import re

# Stage 1: Multi-word phrase corrections (voice mishears + merged/split typos)
_PHRASE_CORRECTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:adtional|aditional|additonal|addtional|aditonal|aditionl|aditinal)\s+(?:acument|acuments|acumente|documant|documants|documnt|documnts|documet|documets|dokment|dokments|docment|docments|doc|docs|document|documents)\b", re.IGNORECASE), "additional document"),
    (re.compile(r"\b(?:add(?:itional)?\s+acuments?|extra\s+acuments?)\b", re.IGNORECASE), "additional document"),
    (re.compile(r"\b(?:red|rate|rait|rat|ret)\s+(?:cart|card|kaard|cardu|kard)\b", re.IGNORECASE), "rate card"),
    (re.compile(r"\b(?:our|hour|ar|ower)\s+(?:meter|miter|metr|meater|metar)\b", re.IGNORECASE), "hour meter"),
    (re.compile(r"\b(?:auto|odo|oddo|odomet|odometr)\s*(?:meter|miter|meater|metr)\b", re.IGNORECASE), "odometer"),
    (re.compile(r"\b(?:all|oil|oyal|oyl)\s+(?:change|chenge|chng|servce|service)\b", re.IGNORECASE), "oil change"),
    (re.compile(r"\b(?:color\s+pie|call\s+a\s+pie|kala\s+pai|kal\s+appai|kalapai|kalappai|kalapi|kalappi|kalapay|kalapaii)\b", re.IGNORECASE), "kalappai"),
    (re.compile(r"\b(?:rota\s+vator|rotor\s+vator|rotter\s+vator|rotta\s+vator|rotavater|rotavetror|rotawator|rottavator|rotavator)\b", re.IGNORECASE), "rotavator"),
    (re.compile(r"\b(?:we\s+call|we\s+cal|v\s+call|vi\s+cal)\b", re.IGNORECASE), "vehicle"),
    (re.compile(r"\b(?:new\s+holand|new\s+hollnd|newholland|newholand)\b", re.IGNORECASE), "New Holland"),
    (re.compile(r"\b(?:john\s+dear|john\s+deer|jon\s+deere|john\s+deere|johndeere|jondeere)\b", re.IGNORECASE), "John Deere"),
    (re.compile(r"\b(?:ashok\s+leland|ashok\s+layland|ashok\s+leyland|ashoke\s+leyland|ashokleyland)\b", re.IGNORECASE), "Ashok Leyland"),
    (re.compile(r"\b(?:massey\s+furguson|massy\s+ferguson|masseyferguson|massey\s+ferguson)\b", re.IGNORECASE), "Massey Ferguson"),
    (re.compile(r"\b(?:indo\s+farm|indofarm|indo\s+fram)\b", re.IGNORECASE), "Indo Farm"),
    (re.compile(r"\b(?:field\s+king|feildking|fieldking)\b", re.IGNORECASE), "Fieldking"),
    (re.compile(r"\b(?:shakti\s+man|shaktimann|shaktiman)\b", re.IGNORECASE), "Shaktiman"),
    (re.compile(r"\b(?:load\s+(?:and\s+)?unload|loading\s+(?:and\s+)?unloading|lod(?:er|ing)?\s+unlod(?:er|ing)?)\b", re.IGNORECASE), "loading unloading"),
    (re.compile(r"\b(?:not\s+payed|not\s+pyed|un\s+paid|un\s+payed|non\s+paid)\b", re.IGNORECASE), "unpaid"),
    (re.compile(r"\b(?:pin\s+code|pin\s+cod|pincod)\b", re.IGNORECASE), "pincode"),
    (re.compile(r"\b(?:log\s*in\s+(?:histroy|histry|histori))\b", re.IGNORECASE), "login history"),
    (re.compile(r"\b(?:back\s*hoe|bac\s*hoe|backho)\b", re.IGNORECASE), "backhoe"),
    (re.compile(r"\b(?:spring\s+kalapai|spring\s+kalapi|spring\s+kalappai)\b", re.IGNORECASE), "Spring kalappai"),
    (re.compile(r"\b(?:spring\s+cultivater|spring\s+caltivator|spring\s+cultivetor)\b", re.IGNORECASE), "Spring Cultivator"),
    (re.compile(r"\b(?:fuel\s+guage|fuel\s+gage|fule\s+gauge)\b", re.IGNORECASE), "fuel gauge"),
    (re.compile(r"\b(?:number\s+plat|numbr\s+plate|nomber\s+plate)\b", re.IGNORECASE), "number plate"),
)

# Stage 2: High-frequency single-word typos & phonetic aliases (lowercase key -> canonical token)
_TYPO_MAP: dict[str, str] = {
    # Vehicles & equipment
    "vehical": "vehicle", "vehicals": "vehicles", "vehicel": "vehicle", "vehicels": "vehicles",
    "vevical": "vehicle", "vevicals": "vehicles", "vevicel": "vehicle", "vevicels": "vehicles",
    "vechicle": "vehicle", "vechicles": "vehicles", "vevhicel": "vehicle", "vevhicels": "vehicles",
    "vevhicle": "vehicle", "vevhicles": "vehicles", "vahicle": "vehicle", "vahicles": "vehicles",
    "vhicle": "vehicle", "vhicles": "vehicles", "veichle": "vehicle", "veichles": "vehicles",
    "vechical": "vehicle", "vechicals": "vehicles", "vehcle": "vehicle", "vehcles": "vehicles",
    "vehicl": "vehicle", "vechcl": "vehicle", "vehecle": "vehicle", "vehikle": "vehicle",
    "veicle": "vehicle", "veicles": "vehicles", "vehicial": "vehicle", "vehcile": "vehicle",
    "vehcil": "vehicle", "vehi": "vehicle", "veh": "vehicle", "vehicales": "vehicles",
    "vehicls": "vehicles", "vehickle": "vehicle", "vechicales": "vehicles",
    "tracter": "tractor", "tracters": "tractors", "traktor": "tractor", "traktors": "tractors",
    "trctor": "tractor", "trctors": "tractors", "tractr": "tractor", "tractrs": "tractors",
    "tracor": "tractor", "tactor": "tractor", "tracher": "tractor", "tractar": "tractor",
    "lory": "lorry", "lorys": "lorry", "laari": "lorry", "lorri": "lorry", "lori": "lorry",
    "lorries": "lorry", "truk": "truck", "trck": "truck", "tiper": "tipper", "tippr": "tipper",
    "harvster": "harvester", "harvstr": "harvester", "harvesterr": "harvester",
    "trailr": "trailer", "triler": "trailer", "traler": "trailer",
    "flet": "fleet", "flett": "fleet",
    # Implements & attachments
    "implemantation": "implement", "implemantations": "implements",
    "implementation": "implement", "implementations": "implements",
    "impliment": "implement", "impliments": "implements",
    "implimentation": "implement", "implimentations": "implements",
    "implemnt": "implement", "implemnts": "implements", "implemt": "implement",
    "implmnt": "implement", "implmnts": "implements", "implment": "implement",
    "implemant": "implement", "implemants": "implements", "impelment": "implement",
    "imlement": "implement", "implemet": "implement", "implemntation": "implement",
    "implentation": "implement", "implmentation": "implement",
    "atachment": "attachment", "attchment": "attachment", "attachement": "attachment",
    "kalapai": "kalappai", "kalapi": "kalappai", "kalappi": "kalappai",
    "kalappay": "kalappai", "kalapay": "kalappai", "kalapaai": "kalappai",
    "kalapaii": "kalappai", "kalpaai": "kalappai",
    "rotater": "rotator", "rotatr": "rotator", "rotetor": "rotator",
    "rottavator": "rotavator", "rotavater": "rotavator", "rotawator": "rotavator",
    "rotovator": "rotavator", "rotovater": "rotavator", "rotavtr": "rotavator",
    "cultivater": "cultivator", "caltivator": "cultivator", "cultivetor": "cultivator", "cltivator": "cultivator", "cultivatir": "cultivator",
    "harow": "harrow", "haro": "harrow", "ploug": "plough", "plouh": "plough", "plaw": "plough",
    "spraier": "sprayer", "spryr": "sprayer", "sedr": "seeder",
    "levlr": "leveler", "leveller": "leveler", "laveller": "leveler",
    "troly": "trolley", "troli": "trolley", "tayr": "tyre", "tyer": "tyre",
    "puncutre": "puncture", "pancher": "puncture", "puncher": "puncture",
    "batry": "battery", "betry": "battery", "cluch": "clutch",
    "grees": "grease", "grise": "grease", "filtr": "filter", "filtar": "filter",
    "baring": "bearing", "bering": "bearing",
    # Documents & attachments
    "adtional": "additional", "aditional": "additional", "additonal": "additional",
    "addtional": "additional", "aditonal": "additional", "aditionl": "additional",
    "aditinal": "additional", "addtnl": "additional",
    "acument": "document", "acuments": "documents", "documant": "document", "documants": "documents",
    "documnt": "document", "documnts": "documents", "dokment": "document", "dokments": "documents",
    "documet": "document", "documets": "documents", "docment": "document", "docments": "documents",
    "docmnt": "document", "docmnts": "documents", "doc": "document", "docs": "documents",
    "docu": "document", "docus": "documents", "documen": "document",
    "inusrance": "insurance", "insurence": "insurance", "insuranc": "insurance", "insurnce": "insurance",
    "permt": "permit", "parmit": "permit", "fitnes": "fitness",
    # Brands / models / masters / fuels
    "brnd": "brand", "brnds": "brands", "barnd": "brand", "barnds": "brands",
    "brnad": "brand", "brnads": "brands", "bran": "brand", "brans": "brands",
    "modl": "model", "modls": "models", "madel": "model", "modle": "model",
    "catgory": "category", "catagory": "category", "catagery": "category",
    "catacary": "category", "catacatery": "category", "categry": "category",
    "catgories": "categories", "catagories": "categories", "cateyies": "categories",
    "mster": "master", "mastr": "master", "mstars": "masters", "mastrs": "masters",
    "fule": "fuel", "feul": "fuel", "ful": "fuel",
    "desiel": "diesel", "disel": "diesel", "deisel": "diesel", "diesal": "diesel", "desal": "diesel", "dizel": "diesel",
    "disl": "diesel", "dzel": "diesel", "disal": "diesel", "deesal": "diesel",
    "petrl": "petrol", "petorl": "petrol", "petroal": "petrol", "ptrol": "petrol",
    "electrc": "electric", "electrik": "electric", "elctric": "electric", "electirc": "electric",
    "hybrd": "hybrid", "hibrid": "hybrid",
    # People & roles
    "clint": "client", "clints": "clients", "cleint": "client", "cleints": "clients",
    "clent": "client", "clents": "clients", "cliant": "client", "clnt": "client",
    "custmer": "customer", "custmers": "customers", "customr": "customer", "customrs": "customers",
    "coustmer": "customer", "coustomer": "customer", "custmr": "customer", "costumer": "customer",
    "drivr": "driver", "drivrs": "drivers", "driwer": "driver", "driwers": "drivers",
    "dirver": "driver", "dirvers": "drivers", "drier": "driver", "drver": "driver",
    "drvr": "driver", "drvrs": "drivers", "driverr": "driver", "dirvr": "driver",
    "oprator": "operator", "operater": "operator", "opratr": "operator",
    "lodr": "loader", "loadr": "loader", "unlodr": "unloader", "unloadr": "unloader",
    "hlpr": "helper", "helpr": "helper", "condctr": "conductor", "conductr": "conductor",
    "ownr": "owner", "ownrs": "owners", "oner": "owner",
    "staf": "staff", "usr": "user", "usrs": "users",
    "licnse": "license", "licens": "license", "lisence": "license", "licnce": "license", "licenc": "license",
    "expir": "expiry", "expirydate": "expiry", "expry": "expiry", "expirng": "expiring",
    # Finance, expenses, salary, payments, maintenance, jobs
    "expence": "expense", "expences": "expenses", "expns": "expense", "expnss": "expenses",
    "expanse": "expense", "expanses": "expenses", "expens": "expense", "expenss": "expenses",
    "expesne": "expense", "exepnse": "expense", "expen": "expense", "exp": "expense",
    "salry": "salary", "sallry": "salary", "salery": "salary", "salaray": "salary",
    "salari": "salary", "sallery": "salary", "salryy": "salary", "slry": "salary",
    "wge": "wage", "wgs": "wages", "batta": "bata",
    "paymnt": "payment", "paymnts": "payments", "pyment": "payment", "pyments": "payments",
    "pament": "payment", "paments": "payments", "paymet": "payment", "paymetns": "payments",
    "payemnt": "payment", "pymnt": "payment", "payed": "paid", "padi": "paid",
    "balence": "balance", "balnce": "balance", "blnce": "balance", "balans": "balance",
    "balace": "balance", "balanc": "balance", "bal": "balance",
    "unpayd": "unpaid", "unpaied": "unpaid", "unpadi": "unpaid",
    "pendng": "pending", "pndng": "pending", "pendin": "pending", "panding": "pending", "pendig": "pending",
    "outstnding": "outstanding", "outstandng": "outstanding", "outstandig": "outstanding",
    "recivable": "receivable", "recevble": "receivable", "receivables": "receivables",
    "overdu": "overdue", "overdw": "overdue",
    "quater": "quarter", "anual": "annual", "percentge": "percentage",
    "unsetld": "unsettled", "unsetled": "unsettled", "unsetteled": "unsettled",
    "setl": "settle", "settl": "settle", "settlemnt": "settlement",
    "maintance": "maintenance", "maintnance": "maintenance", "maintainance": "maintenance",
    "maintaince": "maintenance", "maintanence": "maintenance", "maintenace": "maintenance",
    "mintenance": "maintenance", "maitenance": "maintenance", "mentenance": "maintenance",
    "maint": "maintenance", "maintn": "maintenance",
    "servce": "service", "servis": "service", "servise": "service", "servc": "service", "srvc": "service",
    "invoce": "invoice", "invoic": "invoice", "invce": "invoice",
    "reciept": "receipt", "recipt": "receipt", "receit": "receipt", "rcpt": "receipt",
    "billl": "bill", "bil": "bill", "bils": "bills",
    "reprt": "report", "reprot": "report", "rport": "report", "reprts": "reports", "reprots": "reports",
    "sumry": "summary", "summry": "summary", "sumary": "summary", "summery": "summary",
    "statment": "statement", "statmnt": "statement", "statemnt": "statement",
    "profit": "profit", "proft": "profit", "margn": "margin", "calulate": "calculate",
    "calclate": "calculate", "calculat": "calculate", "cal": "calculate",
    "jbs": "jobs", "jb": "job", "rentl": "rental", "rentel": "rental",
    "colection": "collection", "collectn": "collection", "collecion": "collection",
    "colleciton": "collection", "colction": "collection",
    "waitng": "waiting", "waitting": "waiting", "charg": "charge", "chargs": "charges",
    "orgnisation": "organization", "organisaton": "organization", "orgnization": "organization",
    "terent": "tenant", "tenent": "tenant", "tennat": "tenant", "compny": "company", "cmpny": "company",
    "bnk": "bank", "acount": "account", "accnt": "account", "acnt": "account",
    # Query & action verbs / helpers
    "detials": "details", "dtails": "details", "deails": "details", "detais": "details",
    "detal": "detail", "detil": "detail", "detils": "details", "detailes": "details", "detaills": "details",
    "lsit": "list", "lst": "list", "lis": "list", "lists": "list", "listt": "list", "liist": "list",
    "shw": "show", "sow": "show", "sho": "show", "shwo": "show", "swh": "show",
    "chek": "check", "chck": "check", "cheak": "check",
    "gve": "give", "giv": "give", "geve": "give",
    "fnd": "find", "srch": "search", "serch": "search", "seach": "search",
    "viw": "view", "veiw": "view", "vew": "view",
    "dispaly": "display", "disaply": "display", "disply": "display", "dsplay": "display",
    "updt": "update", "updat": "update", "updte": "update",
    "chng": "change", "chagne": "change", "chaneg": "change",
    "dlt": "delete", "delet": "delete", "delte": "delete", "deleet": "delete",
    "remv": "remove", "remov": "remove", "rmove": "remove",
    "crt": "create", "creat": "create", "cerate": "create", "crate": "create",
    "addd": "add", "ad": "add",
    "conform": "confirm", "confrim": "confirm", "comfirm": "confirm",
    "histroy": "history", "histry": "history", "histori": "history",
    "recrd": "record", "recrds": "records", "recode": "record", "recodes": "records", "recod": "record",
    "statu": "status", "sttus": "status",
    "curnt": "current", "curent": "current", "currnt": "current",
    "avialable": "available", "availble": "available", "avalable": "available",
    "regstered": "registered", "registred": "registered", "regitered": "registered",
    "yesterdy": "yesterday", "yestrday": "yesterday", "yestarday": "yesterday", "yesteray": "yesterday",
    "tody": "today", "todat": "today", "toady": "today",
    "tomorow": "tomorrow", "tommorow": "tomorrow", "tomrw": "tomorrow",
    "moth": "month", "mnth": "month", "wek": "week",
    # Meter / OCR / Open data
    "meater": "meter", "metr": "meter", "miter": "meter", "metar": "meter",
    "odomet": "odometer", "odometr": "odometer", "odometar": "odometer",
    "reding": "reading", "readng": "reading", "redng": "reading", "reeding": "reading",
    "guage": "gauge", "gage": "gauge",
    "weathr": "weather", "wether": "weather", "waether": "weather", "wheather": "weather", "wather": "weather",
    "forcast": "forecast", "forecst": "forecast",
    "distnce": "distance", "distanc": "distance", "distace": "distance", "destance": "distance",
    "pincde": "pincode", "pincod": "pincode",
    "hoiday": "holiday", "holidy": "holiday", "holliday": "holiday",
    "milege": "mileage", "mailege": "mileage", "milage": "mileage",
    # Excel / CSV bulk import
    "exel": "excel", "exl": "excel", "excell": "excel", "xlxs": "xlsx",
    "spredsheet": "spreadsheet", "spreadshet": "spreadsheet", "sheat": "sheet",
    "imprt": "import", "uplaod": "upload", "uplod": "upload", "uplode": "upload",
    "templte": "template", "templete": "template", "bulkupload": "bulk upload",
    "drather": "gather", "gathr": "gather", "extrct": "extract", "readd": "read",
    "notpad": "notepad", "watsapp": "whatsapp", "whasapp": "whatsapp", "jsn": "json",
    "dox": "docx", "docxx": "docx", "pdff": "pdf", "tx": "txt",
    # Gap queries, status, fields & spelling variations
    "cancle": "cancel", "cancled": "cancelled", "canceld": "cancelled", "cansel": "cancel",
    "rattu": "cancelled",
    "maped": "mapped", "mappd": "mapped", "unmaped": "unmapped", "unmappd": "unmapped",
    "fiels": "fields", "feild": "field", "feilds": "fields", "feald": "field",
    "coloum": "column", "colums": "columns", "colmn": "column",
    "speling": "spelling", "spellng": "spelling", "spelin": "spelling",
    "mistack": "mistake", "mistak": "mistake", "mistks": "mistakes",
    "confuction": "confusion", "confusn": "confusion", "confution": "confusion",
    "mached": "matched", "matchd": "matched",
    "houly": "hourly", "horly": "hourly", "hrly": "hourly",
    "chargs": "charges", "chrg": "charge", "ratecard": "rate card",
    "inactiv": "inactive", "inactv": "inactive", "unusd": "unused", "unuesd": "unused",
    "unassignd": "unassigned", "expierd": "expired", "impl": "implement",
    # Common brand spelling slips (mapped cleanly to proper capitalization)
    "swarj": "Swaraj", "swraj": "Swaraj", "sawraj": "Swaraj", "swarraj": "Swaraj",
    "saraj": "Swaraj", "swaraz": "Swaraj", "swraaj": "Swaraj", "sawaraaj": "Swaraj",
    "mahidra": "Mahindra", "mahendra": "Mahindra", "mahindr": "Mahindra", "mhindra": "Mahindra",
    "sonalica": "Sonalika", "sonlika": "Sonalika", "sonalikka": "Sonalika",
    "kuboto": "Kubota", "kubuta": "Kubota", "kobota": "Kubota",
    "leyland": "Leyland", "leland": "Leyland", "layland": "Leyland",
    "eichar": "Eicher", "icher": "Eicher",
    "maruthi": "Maruti", "marut": "Maruti",
    "suzuky": "Suzuki", "suzuki": "Suzuki",
    "farmtrack": "Farmtrac", "powertrack": "Powertrac",
    "massy": "Massey", "furguson": "Ferguson",
    "tafee": "TAFE", "escort": "Escorts",
    "holand": "Holland", "shaktimann": "Shaktiman",
}

# Stage 3: Canonical vocabulary for edit-distance fuzzy fallback (len >= 4)
_CANONICAL_VOCAB: tuple[str, ...] = (
    "vehicle", "vehicles", "tractor", "lorry", "truck", "tipper", "harvester", "trailer", "backhoe", "fleet",
    "implement", "implements", "attachment", "kalappai", "rotavator", "rotator", "cultivator",
    "additional", "document", "documents", "insurance", "permit", "fitness", "license", "expiry", "expiring",
    "brand", "brands", "model", "models", "category", "categories", "master", "masters",
    "fuel", "diesel", "petrol", "electric", "hybrid",
    "client", "clients", "customer", "customers", "driver", "drivers", "operator", "loader", "unloader",
    "helper", "conductor", "owner", "staff", "user", "users", "role", "roles",
    "expense", "expenses", "salary", "wage", "wages", "payroll", "payout", "payment", "payments",
    "balance", "unpaid", "pending", "unsettled", "settlement", "collection", "waiting", "charge", "charges",
    "maintenance", "service", "invoice", "receipt", "report", "reports", "summary", "statement",
    "calculate", "profit", "margin", "mileage", "meter", "odometer", "reading", "gauge",
    "rate", "card", "cards", "rental", "organization", "tenant", "company", "bank", "account",
    "list", "show", "search", "find", "view", "check", "display", "details", "detail", "history", "record", "records",
    "status", "current", "available", "registered", "update", "change", "delete", "remove", "create", "confirm",
    "yesterday", "today", "tomorrow", "month", "week",
    "weather", "forecast", "distance", "pincode", "holiday", "chassis",
)

# Proper nouns, places, brands & stop words NEVER altered by Stage 3 fuzzy matching
_PROTECTED_WORDS: frozenset[str] = frozenset({
    "swaraj", "mahindra", "ashok", "leyland", "tata", "john", "deere", "kubota",
    "sonalika", "eicher", "maruti", "suzuki", "hyundai", "toyota", "honda", "bajaj",
    "yamaha", "royal", "enfield", "force", "bharat", "benz", "volvo", "escorts", "farmtrac",
    "powertrac", "massey", "ferguson", "tafe", "new", "holland", "case", "cat", "jcb",
    "hitachi", "komatsu", "sany", "yanmar", "vst", "captain", "indo", "farm", "solis",
    "preet", "kartar", "hyva", "shaktiman", "fieldking", "maschio", "lemken", "landforce", "dasmesh",
    "gst", "kmpl", "emi", "acre", "acres", "cent", "cents", "hectare", "quintal", "miles",
    "murugan", "ravi", "karthik", "kavin", "kumar", "mani", "selvam", "suresh", "ramesh",
    "arun", "vijay", "ajith", "surya", "prakash", "senthil", "balaji", "ganesh", "saravanan",
    "erode", "coimbatore", "chennai", "madurai", "salem", "tiruppur", "karur", "namakkal",
    "trichy", "thanjavur", "vellore", "dindigul", "gobichettipalayam", "gobi", "bhavani",
    "perundurai", "sathyamangalam", "pollachi", "ooty", "hosur", "bangalore", "bengaluru",
    "kochi", "hyderabad", "mumbai", "delhi", "pune", "kolkata", "tamil", "nadu", "india",
    "general", "standard", "spring", "banana", "small", "large", "heavy", "mini", "nova", "novo",
    "customerid", "vehicleid", "implementassetid", "userid", "ratecardid", "jobid", "expenseid",
    "this", "that", "what", "when", "where", "which", "whom", "whose", "have", "has", "been",
    "with", "from", "into", "about", "over", "under", "after", "before", "only", "also",
    "very", "much", "more", "some", "many", "most", "same", "each", "both", "need", "want",
    "please", "help", "make", "give", "take", "keep", "tell", "know", "will", "would", "could",
    "should", "does", "done", "doing", "made", "paid", "sent", "got", "name", "type", "code",
    "time", "date", "year", "days", "hour", "hours", "acre", "trip", "load", "bags", "feet",
    "tons", "fixed", "cash", "upi", "neft", "rtgs", "cheque", "own", "lease", "active", "inactive",
    "nethu", "innaiku", "naalai", "pona", "indha", "andha", "evlo", "eppo", "epdi", "ethu",
    "yaar", "enga", "vandi", "selavu", "maathu", "podu", "pannu", "thooku", "neeku", "kaasu",
    "panam", "kattu", "bakki", "baakki", "sambalam", "bata", "vela", "velai", "kooli",
    "varavu", "kadan", "naal", "maasam", "masam", "vaaram", "kaattu", "sollu", "kudu",
    "paaru", "enna", "ella", "motham", "iruku", "irukka", "venum", "venam", "illa", "illai",
    "mazhai", "malai", "vaanilai", "dhooram", "vidumurai", "seri", "sari", "aama", "aamam",
    "vanakkam", "namaste", "mudiyuma", "yaarukku", "kudukkanum", "tharanum", "vaanganum",
    "varanum", "aagum", "aachu", "pochu", "pottuten", "kuduthuten", "eduthuten",
    "baki", "udhar", "kamai", "munafa", "nuksan", "bhada", "kiraya", "marammat", "hisab", "tanki", "paisa", "mila", "mausum",
})

_PLATE_OR_CODE_RE = re.compile(
    r"^(?:[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{3,4}|\d{2}BH\d{4}[A-Z]{1,2}|[A-Z]{2,5}-\d+|\d+[A-Z]{2}\d+|20\d{2}-\d{2}-\d{2}|\d+(?:\.\d+)?)$",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_VOWELS_RE = re.compile(r"[aeiouy]")


def _consonant_skeleton(word: str) -> str:
    if not word:
        return ""
    head = word[0]
    rest = _VOWELS_RE.sub("", word[1:])
    dedup = re.sub(r"(.)\1+", r"\1", head + rest)
    return dedup


def _fuzzy_match_token(low: str) -> str | None:
    if len(low) < 5 or low in _PROTECTED_WORDS or low in _CANONICAL_VOCAB:
        return None
    if any(ch.isdigit() for ch in low):
        return None

    skel = _consonant_skeleton(low)
    best_word: str | None = None
    best_score = 0.0
    threshold = 0.80 if len(low) >= 6 else 0.78

    for cand in _CANONICAL_VOCAB:
        if abs(len(cand) - len(low)) > 3:
            continue
        if cand[0] != low[0] and _consonant_skeleton(cand)[:2] != skel[:2]:
            continue
        ratio = SequenceMatcher(None, low, cand).ratio()
        if skel and _consonant_skeleton(cand) == skel and len(skel) >= 3:
            ratio = max(ratio, 0.84)
        if ratio > best_score:
            best_score = ratio
            best_word = cand

    return best_word if best_score >= threshold else None


def correct_fleet_text(text: str) -> str:
    """Normalizes common fleet spelling errors and voice-to-text mishears without corrupting names/plates/IDs."""
    raw = (text or "").strip()
    if not raw:
        return ""

    # Temporarily stash URLs
    stashed: list[str] = []

    def _stash_url(m: re.Match[str]) -> str:
        stashed.append(m.group(0))
        return f"__URL_{len(stashed) - 1}__"

    working = _URL_RE.sub(_stash_url, raw)

    # Stage 1: Phrase corrections
    for pat, repl in _PHRASE_CORRECTIONS:
        working = pat.sub(repl, working)

    # Stage 2 & 3: Token-level corrections preserving plates, codes, numbers, and proper nouns
    def _replace_token(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("__URL_") or _PLATE_OR_CODE_RE.match(tok):
            return tok
        low = tok.lower()
        if low in _TYPO_MAP:
            return _TYPO_MAP[low]
        fuzzy = _fuzzy_match_token(low)
        return fuzzy if fuzzy is not None else tok

    working = re.sub(r"[A-Za-z0-9][A-Za-z0-9\-_.]*", _replace_token, working)

    for idx, url in enumerate(stashed):
        working = working.replace(f"__URL_{idx}__", url)

    return re.sub(r"\s+", " ", working).strip()


def correct_words(tokens: set[str]) -> set[str]:
    """Expands a word set with corrected canonical forms of every misspelled token."""
    out = set(tokens)
    for tok in tokens:
        low = tok.lower()
        if low in _TYPO_MAP:
            mapped = _TYPO_MAP[low].lower()
            out.add(mapped)
        else:
            fuzzy = _fuzzy_match_token(low)
            if fuzzy is not None:
                out.add(fuzzy)
    return out


def is_fuzzy_domain_noise_word(token: str) -> bool:
    """True when a raw token was a known typo for a generic domain/stop word (e.g. 'vehical', 'drivr', 'detials')."""
    low = (token or "").strip().lower()
    if not low or low in _PROTECTED_WORDS:
        return False
    if low in _TYPO_MAP:
        mapped = _TYPO_MAP[low].lower()
        # Keep proper brand/asset words so brand searches like 'swarj' -> 'Swaraj' are preserved!
        if mapped in {
            "swaraj", "mahindra", "sonalika", "kubota", "leyland", "eicher", "maruti", "suzuki",
            "kalappai", "rotator", "rotavator", "cultivator", "diesel", "petrol", "electric", "hybrid",
            "tractor", "lorry", "truck", "tipper", "harvester", "trailer", "backhoe",
        }:
            return False
        return True
    fuzzy = _fuzzy_match_token(low)
    if fuzzy and fuzzy in {
        "vehicle", "vehicles", "implement", "implements", "additional", "document", "documents",
        "brand", "brands", "model", "models", "category", "categories", "master", "masters",
        "client", "clients", "customer", "customers", "driver", "drivers", "expense", "expenses",
        "salary", "payment", "payments", "balance", "maintenance", "service", "report", "reports",
        "list", "show", "search", "find", "view", "check", "display", "details", "detail",
        "history", "record", "records", "status", "current", "available", "registered",
    }:
        return True
    return False
