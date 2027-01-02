from __future__ import annotations

import re
from typing import Any

from app.ocr.local_bill_ocr import _norm_plate, parse_trams_ocr_text
from app.ocr.rto_decoder import (
    decode_indian_plate,
    fix_indian_plate_ocr_confusables,
    normalize_fuel_combination,
)

# (keywords, canonical_brand, default_category, default_type, supports_implements, default_fuel)
_VEHICLE_BRAND_RULES: tuple[tuple[tuple[str, ...], str, str, str, bool, str], ...] = (
    (("mahindra", "novo", "arjun", "yuvo", "jivo", "bhoomiputra", "475 di", "575 di", "755 di", "275 di", "585 di"), "Mahindra", "Tractor", "Tractor", True, "Diesel"),
    (("swaraj", "855 fe", "744 fe", "735 fe", "744 xt", "963 fe", "843 xm", "834 xm", "724 xm", "target 630"), "Swaraj", "Tractor", "Tractor", True, "Diesel"),
    (("john deere", "johndeere", "5050 d", "5045 d", "5105", "5310", "5210", "5405"), "John Deere", "Tractor", "Tractor", True, "Diesel"),
    (("massey", "ferguson", "tafe", "1035 di", "241 di", "7250 di", "9500"), "Massey Ferguson", "Tractor", "Tractor", True, "Diesel"),
    (("kubota", "mu4501", "mu5501", "mu5502", "l4508"), "Kubota", "Tractor", "Tractor", True, "Diesel"),
    (("sonalika", "di 750", "di 60", "di 35", "sikander", "tiger di"), "Sonalika", "Tractor", "Tractor", True, "Diesel"),
    (("new holland", "newholland", "3630", "3230", "5620", "4710"), "New Holland", "Tractor", "Tractor", True, "Diesel"),
    (("farmtrac", "powertrac", "escorts", "euro 50", "euro 45", "6055"), "Escorts", "Tractor", "Tractor", True, "Diesel"),
    (("eicher", "eicher 380", "eicher 485", "eicher 551", "eicher 557"), "Eicher", "Tractor", "Tractor", True, "Diesel"),
    (("vst shakti", "vst mitra", "shakti mt"), "VST Shakti", "Tractor", "Tractor", True, "Diesel"),
    (("jcb", "3dx", "4dx", "backhoe", "js140", "js205"), "JCB", "Earthmover", "Backhoe Loader", False, "Diesel"),
    (("hitachi", "tata hitachi", "ex200", "zaxis"), "Hitachi", "Earthmover", "Excavator", False, "Diesel"),
    (("kobelco", "komatsu", "sany", "cat", "caterpillar"), "Heavy Equipment", "Earthmover", "Excavator", False, "Diesel"),
    (("ashok leyland", "ashokleyland", "bada dost", "dost+", "dost strong", "partner", "ecomet", "switch eiv", "avtr"), "Ashok Leyland", "Commercial", "Lorry", False, "Diesel"),
    (("bharatbenz", "bharat benz"), "BharatBenz", "Commercial", "Lorry", False, "Diesel"),
    (("force traveller", "traveller", "tempo traveller"), "Force Motors", "Commercial", "Van", False, "Diesel"),
    (("swaraj mazda", "sml isuzu"), "SML Isuzu", "Commercial", "Lorry", False, "Diesel"),
    (("eicher pro", "blazo", "furio"), "Commercial Fleet", "Commercial", "Lorry", False, "Diesel"),
    (("combine harvester", "paddy harvester", "kartar", "preet", "class dominator", "claas"), "Harvester Works", "Agriculture", "Harvester", False, "Diesel"),
    (("tata", "nexon", "tiago", "tigor", "punch", "altroz", "intra", "lpt", "prima", "signa"), "Tata", "Commercial", "Mini Truck", False, "Diesel"),
    (("maruti", "suzuki", "eeco", "wagonr", "ertiga", "dzire", "swift", "super carry", "grand vitara"), "Maruti Suzuki", "Passenger", "Car", False, "Petrol"),
    (("hyundai", "creta", "venue", "verna", "aura", "i20", "kona", "ioniq"), "Hyundai", "Passenger", "Car", False, "Petrol"),
    (("toyota", "innova", "hycross", "hyryder", "fortuner", "hilux"), "Toyota", "Passenger", "SUV", False, "Diesel"),
    (("honda", "amaze", "elevate", "e:hev"), "Honda", "Passenger", "Car", False, "Petrol"),
    (("mg", "zs ev", "comet ev", "windsor ev"), "MG", "Passenger", "SUV", False, "Electric"),
    (("byd", "atto 3", "e6", "k9"), "BYD", "Passenger", "SUV", False, "Electric"),
    (("olectra", "switch mobility"), "Olectra", "Commercial", "Bus", False, "Electric"),
    (("ola electric", "s1 pro", "s1 air", "s1 x"), "Ola Electric", "Two-Wheeler", "Scooter", False, "Electric"),
    (("ather", "450x", "450s", "rizta"), "Ather", "Two-Wheeler", "Scooter", False, "Electric"),
    (("tvs iqube", "iqube", "tvs king"), "TVS", "Two-Wheeler", "Scooter", False, "Electric"),
    (("bajaj", "chetak", "maxima", "bajaj re"), "Bajaj", "Three-Wheeler", "Auto", False, "Petrol + CNG"),
    (("piaggio", "ape"), "Piaggio", "Three-Wheeler", "Auto", False, "CNG"),
    (("vande bharat", "shatabdi", "rajdhani", "duronto", "indian railways", "wap7", "wap5", "wdg4", "wgm", "locomotive", "rail coach", "railcar", "metro rail", "train", "express train"), "Rail Transport", "Rail / Train", "Train", True, "Electric"),
    (("demu", "memu", "wdm", "diesel loco"), "Rail Transport", "Rail / Train", "Train", True, "Diesel"),
    (("liebherr", "grove", "terex", "mobile crane", "tower crane"), "Crane Works", "Industrial", "Crane", False, "Diesel"),
    (("forklift", "linde"), "Industrial Lift", "Industrial", "Forklift", False, "Electric"),
    (("kirloskar", "cummins", "genset", "generator"), "Power Systems", "Industrial", "Generator", False, "Diesel"),
)

# Model-level spec Knowledge Base: works at 0 tokens whenever model or brand+model is entered
_MODEL_SPEC_KB: tuple[dict[str, Any], ...] = (
    {"kws": ("novo 755", "755 di"), "brand": "Mahindra", "model": "NOVO 755 DI", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 34.0, "power": "75 HP Turbo Diesel (4WD/2WD)", "service": "250 Hours"},
    {"kws": ("novo 605", "605 di", "arjun novo"), "brand": "Mahindra", "model": "Arjun NOVO 605 DI", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 33.5, "power": "57 HP Heavy-Duty Diesel", "service": "250 Hours"},
    {"kws": ("585 di", "yuvo 585"), "brand": "Mahindra", "model": "Yuvo Tech+ 585 DI", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 32.0, "power": "49 HP 4-Cyl Diesel", "service": "250 Hours"},
    {"kws": ("575 di", "yuvo 575"), "brand": "Mahindra", "model": "Yuvo Tech+ 575 DI", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 31.0, "power": "47 HP Diesel", "service": "250 Hours"},
    {"kws": ("475 di", "yuvo 475"), "brand": "Mahindra", "model": "475 DI", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 30.0, "power": "42 HP Diesel", "service": "250 Hours"},
    {"kws": ("275 di",), "brand": "Mahindra", "model": "275 DI TU", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 29.0, "power": "39 HP Diesel", "service": "250 Hours"},
    {"kws": ("963 fe", "swaraj 963"), "brand": "Swaraj", "model": "963 FE", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 34.0, "power": "60–65 HP Heavy Diesel", "service": "250 Hours"},
    {"kws": ("855 fe", "swaraj 855"), "brand": "Swaraj", "model": "855 FE", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 33.0, "power": "52–55 HP 3-Cyl Diesel", "service": "250 Hours"},
    {"kws": ("744 fe", "744 xt", "swaraj 744"), "brand": "Swaraj", "model": "744 FE", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 32.0, "power": "48 HP Diesel", "service": "250 Hours"},
    {"kws": ("735 fe", "735 xt", "swaraj 735"), "brand": "Swaraj", "model": "735 FE", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 29.0, "power": "39 HP Diesel", "service": "250 Hours"},
    {"kws": ("843 xm", "swaraj 843"), "brand": "Swaraj", "model": "843 XM", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 31.0, "power": "45 HP Diesel", "service": "250 Hours"},
    {"kws": ("724 xm", "swaraj 724"), "brand": "Swaraj", "model": "724 XM", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 26.0, "power": "25–30 HP Orchard Diesel", "service": "250 Hours"},
    {"kws": ("5405",), "brand": "John Deere", "model": "5405 GearPro", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 34.0, "power": "63 HP Turbo Diesel", "service": "500 Hours"},
    {"kws": ("5310",), "brand": "John Deere", "model": "5310 GearPro", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 34.0, "power": "55 HP Turbo Diesel", "service": "500 Hours"},
    {"kws": ("5210",), "brand": "John Deere", "model": "5210 GearPro", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 33.0, "power": "50 HP Turbo Diesel", "service": "500 Hours"},
    {"kws": ("5050",), "brand": "John Deere", "model": "5050 D", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 32.0, "power": "50 HP Diesel", "service": "500 Hours"},
    {"kws": ("5045", "5105"), "brand": "John Deere", "model": "5045 D", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 31.0, "power": "40–45 HP Diesel", "service": "500 Hours"},
    {"kws": ("1035 di", "mf 1035"), "brand": "Massey Ferguson", "model": "1035 DI", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 29.0, "power": "36 HP Simpson Diesel", "service": "250 Hours"},
    {"kws": ("241 di", "mf 241"), "brand": "Massey Ferguson", "model": "241 DI", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 30.0, "power": "42 HP Diesel", "service": "250 Hours"},
    {"kws": ("7250 di", "mf 7250"), "brand": "Massey Ferguson", "model": "7250 DI", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 32.0, "power": "46–50 HP Diesel", "service": "250 Hours"},
    {"kws": ("di 750", "sonalika 750"), "brand": "Sonalika", "model": "DI 750 III", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 33.0, "power": "55 HP 4-Cyl Diesel", "service": "250 Hours"},
    {"kws": ("di 60", "sonalika 60"), "brand": "Sonalika", "model": "DI 60 Sikander", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 34.0, "power": "60 HP Heavy Diesel", "service": "250 Hours"},
    {"kws": ("di 35", "sonalika 35"), "brand": "Sonalika", "model": "DI 35 Sikander", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 29.0, "power": "39 HP Diesel", "service": "250 Hours"},
    {"kws": ("3630 tx", "new holland 3630"), "brand": "New Holland", "model": "3630 TX Plus", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 33.0, "power": "55 HP 3-Cyl Diesel", "service": "300 Hours"},
    {"kws": ("3230 tx", "new holland 3230"), "brand": "New Holland", "model": "3230 TX", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 31.0, "power": "42 HP Diesel", "service": "300 Hours"},
    {"kws": ("eicher 380",), "brand": "Eicher", "model": "380", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 30.0, "power": "40 HP Simpson Diesel", "service": "250 Hours"},
    {"kws": ("eicher 485",), "brand": "Eicher", "model": "485", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 31.0, "power": "45 HP Diesel", "service": "250 Hours"},
    {"kws": ("eicher 551", "eicher 557"), "brand": "Eicher", "model": "551", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 32.0, "power": "49–50 HP Diesel", "service": "250 Hours"},
    {"kws": ("mu4501", "mu 4501"), "brand": "Kubota", "model": "MU4501", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 31.0, "power": "45 HP E-CDIS Diesel", "service": "300 Hours"},
    {"kws": ("mu5502", "mu5501"), "brand": "Kubota", "model": "MU5502", "cat": "Tractor", "type": "Tractor", "fuel": "Diesel", "impl": True, "speed": 33.0, "power": "55 HP Diesel", "service": "300 Hours"},
    {"kws": ("3dx", "jcb 3dx"), "brand": "JCB", "model": "3DX Super", "cat": "Earthmover", "type": "Backhoe Loader", "fuel": "Diesel", "impl": False, "speed": 38.0, "power": "74 HP Turbo Diesel Backhoe", "service": "500 Hours"},
    {"kws": ("js140", "js205"), "brand": "JCB", "model": "JS140 / JS205", "cat": "Earthmover", "type": "Excavator", "fuel": "Diesel", "impl": False, "speed": 5.5, "power": "Tracked Hydraulic Excavator", "service": "500 Hours"},
    {"kws": ("nexon ev",), "brand": "Tata", "model": "Nexon EV", "cat": "Passenger", "type": "SUV", "fuel": "Electric", "impl": False, "speed": 150.0, "power": "30–45 kWh LFP EV Battery", "service": "15,000 km"},
    {"kws": ("tiago ev",), "brand": "Tata", "model": "Tiago EV", "cat": "Passenger", "type": "Car", "fuel": "Electric", "impl": False, "speed": 120.0, "power": "19.2–24 kWh EV Battery", "service": "15,000 km"},
    {"kws": ("punch ev",), "brand": "Tata", "model": "Punch EV", "cat": "Passenger", "type": "SUV", "fuel": "Electric", "impl": False, "speed": 140.0, "power": "25–35 kWh EV Battery", "service": "15,000 km"},
    {"kws": ("tigor ev", "xpres-t"), "brand": "Tata", "model": "Tigor EV / XPRES-T", "cat": "Passenger", "type": "Car", "fuel": "Electric", "impl": False, "speed": 120.0, "power": "26 kWh Fleet EV Battery", "service": "15,000 km"},
    {"kws": ("ace ev",), "brand": "Tata", "model": "Ace EV", "cat": "Commercial", "type": "Mini Truck", "fuel": "Electric", "impl": False, "speed": 60.0, "power": "21.3 kWh LCV EV (600 kg Payload)", "service": "10,000 km"},
    {"kws": ("xuv400",), "brand": "Mahindra", "model": "XUV400 EV", "cat": "Passenger", "type": "SUV", "fuel": "Electric", "impl": False, "speed": 150.0, "power": "34.5–39.4 kWh EV", "service": "15,000 km"},
    {"kws": ("bolero pik-up", "bolero pickup", "bolero maxx", "bolero camper"), "brand": "Mahindra", "model": "Bolero Pik-Up", "cat": "Commercial", "type": "Pickup", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "75–80 HP m2DiCR Diesel (1700 kg)", "service": "10,000 km"},
    {"kws": ("bolero",), "brand": "Mahindra", "model": "Bolero", "cat": "Passenger", "type": "SUV", "fuel": "Diesel", "impl": False, "speed": 125.0, "power": "75 HP 1.5L Diesel", "service": "10,000 km"},
    {"kws": ("innova crysta", "innova"), "brand": "Toyota", "model": "Innova Crysta", "cat": "Passenger", "type": "SUV", "fuel": "Diesel", "impl": False, "speed": 170.0, "power": "148 HP 2.4L GD Diesel", "service": "10,000 km"},
    {"kws": ("fortuner",), "brand": "Toyota", "model": "Fortuner", "cat": "Passenger", "type": "SUV", "fuel": "Diesel", "impl": False, "speed": 180.0, "power": "201 HP 2.8L Diesel", "service": "10,000 km"},
    {"kws": ("treo", "zor grand"), "brand": "Mahindra", "model": "Treo Electric", "cat": "Three-Wheeler", "type": "Auto", "fuel": "Electric", "impl": False, "speed": 55.0, "power": "7.37–10.2 kWh EV", "service": "10,000 km"},
    {"kws": ("zs ev",), "brand": "MG", "model": "ZS EV", "cat": "Passenger", "type": "SUV", "fuel": "Electric", "impl": False, "speed": 175.0, "power": "50.3 kWh EV Battery", "service": "15,000 km"},
    {"kws": ("comet ev",), "brand": "MG", "model": "Comet EV", "cat": "Passenger", "type": "Car", "fuel": "Electric", "impl": False, "speed": 100.0, "power": "17.3 kWh City EV", "service": "10,000 km"},
    {"kws": ("atto 3",), "brand": "BYD", "model": "Atto 3", "cat": "Passenger", "type": "SUV", "fuel": "Electric", "impl": False, "speed": 160.0, "power": "60.48 kWh Blade EV", "service": "20,000 km"},
    {"kws": ("s1 pro", "ola s1"), "brand": "Ola Electric", "model": "S1 Pro", "cat": "Two-Wheeler", "type": "Scooter", "fuel": "Electric", "impl": False, "speed": 120.0, "power": "4 kWh EV Motor", "service": "5,000 km"},
    {"kws": ("450x", "ather"), "brand": "Ather", "model": "450X", "cat": "Two-Wheeler", "type": "Scooter", "fuel": "Electric", "impl": False, "speed": 90.0, "power": "3.7 kWh EV Motor", "service": "5,000 km"},
    {"kws": ("ace gold cng", "ace cng"), "brand": "Tata", "model": "Ace Gold CNG+", "cat": "Commercial", "type": "Mini Truck", "fuel": "Petrol + CNG", "impl": False, "speed": 70.0, "power": "694 cc Bi-Fuel CNG/Petrol (640 kg)", "service": "10,000 km"},
    {"kws": ("intra v20",), "brand": "Tata", "model": "Intra V20 Bi-Fuel", "cat": "Commercial", "type": "Pickup", "fuel": "Petrol + CNG", "impl": False, "speed": 80.0, "power": "1199 cc Bi-Fuel Petrol+CNG (1000 kg)", "service": "10,000 km"},
    {"kws": ("intra v30", "intra v50"), "brand": "Tata", "model": "Intra V30 / V50", "cat": "Commercial", "type": "Pickup", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "1496 cc DI Diesel (1300–1500 kg)", "service": "10,000 km"},
    {"kws": ("super carry",), "brand": "Maruti Suzuki", "model": "Super Carry S-CNG", "cat": "Commercial", "type": "Mini Truck", "fuel": "Petrol + CNG", "impl": False, "speed": 80.0, "power": "1196 cc Bi-Fuel Petrol+CNG (625 kg)", "service": "10,000 km"},
    {"kws": ("eeco cng", "eeco s-cng"), "brand": "Maruti Suzuki", "model": "Eeco S-CNG", "cat": "Passenger", "type": "Van", "fuel": "Petrol + CNG", "impl": False, "speed": 140.0, "power": "1197 cc Bi-Fuel Petrol+CNG", "service": "10,000 km"},
    {"kws": ("wagonr cng", "ertiga cng", "dzire cng", "tour s cng", "tour m cng"), "brand": "Maruti Suzuki", "model": "S-CNG Bi-Fuel", "cat": "Passenger", "type": "Car", "fuel": "Petrol + CNG", "impl": False, "speed": 150.0, "power": "Dual Tank Petrol + CNG", "service": "10,000 km"},
    {"kws": ("hycross", "hyryder", "grand vitara", "city e:hev"), "brand": "Toyota", "model": "Hybrid EV", "cat": "Passenger", "type": "SUV", "fuel": "Petrol + Electric", "impl": False, "speed": 175.0, "power": "Strong Hybrid Petrol + Electric Motor", "service": "10,000 km"},
    {"kws": ("bada dost",), "brand": "Ashok Leyland", "model": "Bada Dost i4", "cat": "Commercial", "type": "Pickup", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "1478 cc 80 HP Diesel (1860 kg)", "service": "10,000 km"},
    {"kws": ("dost cng",), "brand": "Ashok Leyland", "model": "Dost CNG", "cat": "Commercial", "type": "Pickup", "fuel": "CNG", "impl": False, "speed": 75.0, "power": "1478 cc CNG Commercial (1250 kg)", "service": "10,000 km"},
    {"kws": ("dost", "ashok leyland dost"), "brand": "Ashok Leyland", "model": "Dost+", "cat": "Commercial", "type": "Pickup", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "1478 cc 70 HP Diesel (1500 kg)", "service": "10,000 km"},
    {"kws": ("ecomet",), "brand": "Ashok Leyland", "model": "Ecomet 1615 HE", "cat": "Commercial", "type": "Lorry", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "150 HP H-Series BS6 Diesel (16.1T GVW)", "service": "40,000 km"},
    {"kws": ("partner",), "brand": "Ashok Leyland", "model": "Partner 4/6 Tyre", "cat": "Commercial", "type": "Lorry", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "140 HP ZD30 Diesel LCV", "service": "20,000 km"},
    {"kws": ("bharatbenz 1617", "1617r"), "brand": "BharatBenz", "model": "1617R", "cat": "Commercial", "type": "Lorry", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "170 HP 4D34i BS6 Diesel (16.2T GVW)", "service": "40,000 km"},
    {"kws": ("bharatbenz 2823", "2823c", "3523"), "brand": "BharatBenz", "model": "2823C Tipper", "cat": "Commercial", "type": "Tipper", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "240 HP OM926 Heavy Diesel (28T GVW)", "service": "40,000 km"},
    {"kws": ("lpt 1618", "1618", "lpt 1918"), "brand": "Tata", "model": "LPT 1618", "cat": "Commercial", "type": "Lorry", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "180 HP Cummins BS6 Diesel", "service": "40,000 km"},
    {"kws": ("signa 2823", "signa 1918", "prima"), "brand": "Tata", "model": "Signa Heavy Truck", "cat": "Commercial", "type": "Lorry", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "220–250 HP Heavy Diesel", "service": "40,000 km"},
    {"kws": ("eicher pro 2049", "pro 2049", "eicher pro 3015", "pro 3015"), "brand": "Eicher", "model": "Pro 2049 / 3015", "cat": "Commercial", "type": "Lorry", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "100–160 HP E474 Diesel", "service": "30,000 km"},
    {"kws": ("blazo", "furio"), "brand": "Mahindra", "model": "Blazo / Furio", "cat": "Commercial", "type": "Lorry", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "200–280 HP mPOWER Diesel", "service": "40,000 km"},
    {"kws": ("avtr 1920", "avtr 2820", "avtr 3520", "1920", "2820", "3520"), "brand": "Ashok Leyland", "model": "AVTR Heavy Truck", "cat": "Commercial", "type": "Lorry", "fuel": "Diesel", "impl": False, "speed": 80.0, "power": "200–250 HP H-Series BS6 Diesel", "service": "40,000 km"},
    {"kws": ("force traveller", "traveller"), "brand": "Force Motors", "model": "Traveller", "cat": "Commercial", "type": "Van", "fuel": "Diesel", "impl": False, "speed": 90.0, "power": "115 HP FM 2.6 CR ED Diesel", "service": "15,000 km"},
    {"kws": ("kartar 4000", "combine harvester", "paddy harvester"), "brand": "Harvester Works", "model": "Combine Harvester", "cat": "Agriculture", "type": "Harvester", "fuel": "Diesel", "impl": False, "speed": 25.0, "power": "101 HP Heavy Diesel Harvester", "service": "250 Hours"},
    {"kws": ("ace gold",), "brand": "Tata", "model": "Ace Gold Diesel", "cat": "Commercial", "type": "Mini Truck", "fuel": "Diesel", "impl": False, "speed": 70.0, "power": "700 cc 20 HP Diesel (750 kg)", "service": "10,000 km"},
    {"kws": ("bajaj re",), "brand": "Bajaj", "model": "RE Compact", "cat": "Three-Wheeler", "type": "Auto", "fuel": "Petrol + CNG", "impl": False, "speed": 65.0, "power": "236 cc Bi-Fuel CNG/LPG", "service": "5,000 km"},
)

_IMPLEMENT_RULES: tuple[tuple[tuple[str, ...], str, str, str], ...] = (
    (("rotavator", "rotator", "rotary tiller", "gear drive", "chain drive", "multi speed", "shaktiman", "maschio"), "Rotavator", "Rotavator Implement", "Tractor"),
    (("spring cultivator", "spring loaded", "spring kalappai", "spring tyne", "spring tine"), "Spring Cultivator", "Spring Loaded Cultivator", "Tractor"),
    (("duck foot", "duckfoot", "rigid cultivator", "rigid kalappai"), "Kalappai", "Rigid Duck Foot Cultivator", "Tractor"),
    (("cultivator", "kalappai", "kalapai", "plough", "plow"), "Kalappai", "Kalappai Cultivator", "Tractor"),
    (("private carrier", "tipper trailer", "hydraulic trailer", "tractor trailer", "trailer", "trolley"), "Trailer", "Tractor Trailer", "Tractor"),
    (("reversible plough", "mb plough", "mb plow", "disc plough", "disc harrow", "harrow"), "Disc Plough", "Disc Plough", "Tractor"),
    (("laser leveller", "land leveller", "leveller", "leveler", "dozer blade"), "Leveller", "Land Leveller", "Tractor"),
    (("seed drill", "planter", "seeder"), "Seed Drill", "Seed Drill", "Tractor"),
    (("boom sprayer", "power sprayer", "sprayer"), "Sprayer", "Agricultural Sprayer", "Tractor"),
    (("subsoiler", "sub soiler", "chisel plough"), "Subsoiler", "Subsoiler Ripper", "Tractor"),
    (("ridger", "bund former", "furrow maker"), "Ridger", "Tractor Ridger", "Tractor"),
    (("puddler", "cage wheel", "half cage", "full cage"), "Cage Wheel", "Puddling Cage Wheel", "Tractor"),
    (("post hole digger", "auger digger"), "Post Hole Digger", "Post Hole Digger", "Tractor"),
    (("chaff cutter", "fodder cutter"), "Chaff Cutter", "Chaff Cutter", "Tractor"),
    (("baler", "straw baler", "rotary slasher"), "Baler", "Farm Attachment", "Tractor"),
)

_TYNE_WORD_MAP = {"three": "3", "five": "5", "seven": "7", "nine": "9", "eleven": "11", "thirteen": "13"}
_PHONE_RE = re.compile(r"\b(?:0?\d{4,5}[\s-]?\d{5,6}|[6-9]\d{9})\b")


def _kw_match(text_low: str, kw: str) -> bool:
    """Boundary-aware keyword check so 'train' never hits 'training' and 'cat' never hits 'category'."""
    if not kw or not text_low:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", text_low) is not None


def _extract_tyne_count(text_low: str) -> str | None:
    m = re.search(r"\b(3|5|7|9|11|13|three|five|seven|nine|eleven|thirteen)\s*-?\s*(?:tyne|tine|kalappai|kalapai|furrow)\b", text_low)
    if not m:
        return None
    tok = m.group(1).lower()
    return _TYNE_WORD_MAP.get(tok, tok)


def _strip_bumper_slogans(val: str | None) -> str | None:
    if not val:
        return None
    # Strip pure Tamil/Devanagari decorative bumper slogans from brand/model identifiers
    cleaned = re.sub(r"[\u0B80-\u0BFF\u0900-\u097F]+", " ", val)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|/,.")
    return cleaned or None


def _clean_str(val: object, max_len: int = 120) -> str | None:
    if not isinstance(val, str):
        return None
    s = re.sub(r"\s+", " ", val).strip()
    return s[:max_len] if s else None


def _clean_plate_strict(raw: object) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = fix_indian_plate_ocr_confusables(raw) or ""
    if not cleaned or re.fullmatch(r"\d{5,12}", cleaned):
        return None
    if re.fullmatch(r"\d{2}BH\d{4}[A-Z]{1,2}", cleaned):
        return cleaned
    if re.fullmatch(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{3,4}", cleaned):
        return cleaned
    if re.fullmatch(r"\d{2}[A-Z]{1,3}\d{3,4}", cleaned):
        return cleaned
    normed = _norm_plate(raw)
    return fix_indian_plate_ocr_confusables(normed) if normed else None


def _first_present(*vals: object) -> str | None:
    for v in vals:
        s = _clean_str(v)
        if s:
            return s
    return None


def match_model_kb(text_blob: str) -> dict[str, Any] | None:
    low = (text_blob or "").lower()
    if not low:
        return None
    # Strip phone numbers before model matching so '9842721444' never hits numeric model codes
    low = _PHONE_RE.sub(" ", low)
    for entry in _MODEL_SPEC_KB:
        if any(_kw_match(low, kw) for kw in entry["kws"]):
            return entry
    return None


def enrich_multi_asset_extraction(
    vision_parsed: dict[str, Any],
    raw_ocr_hint: str | None,
    expected_kind: str,
    vehicle_hint: str | None,
    image_count: int = 1,
) -> dict[str, Any]:
    """
    Combines Vision AI JSON output with Indian RTO decoding (plate color -> EV/Commercial/Rental,
    state/office lookup), joined fuel normalization (Petrol + CNG, Electric, Diesel, Petrol + Electric, etc.),
    and the Indian Tractor/Truck/EV/Implement Knowledge Base.
    """
    out = dict(vision_parsed or {})
    exp = (expected_kind or "auto").strip().lower()

    det_text = _clean_str(out.get("detected_text"), 600) or ""
    raw_hint = (raw_ocr_hint or "").strip()
    notes_list = [str(n).strip() for n in (out.get("per_image_notes") or []) if isinstance(n, str) and n.strip()]
    fuel_signals = [str(s).strip() for s in (out.get("fuel_signals") or []) if isinstance(s, str) and s.strip()]
    joined_blob = " ".join(
        p for p in [
            det_text,
            raw_hint,
            str(out.get("document_title") or ""),
            str(out.get("brand_hint") or ""),
            str(out.get("model_hint") or ""),
            str(out.get("vehicle_type_hint") or ""),
            str(out.get("vehicle_category_hint") or ""),
            str(out.get("fuel_type_hint") or ""),
            str(out.get("implement_category_hint") or ""),
            str(out.get("implement_name_hint") or ""),
            str(out.get("asset_description_hint") or ""),
            " ".join(notes_list),
            " ".join(fuel_signals),
        ] if p
    )
    low = joined_blob.lower()

    # 1. Strip out workshop phones and decode plate + plate color -> RTO + EV detection
    plate_candidate = _clean_plate_strict(out.get("vehicle_hint")) or _clean_plate_strict(vehicle_hint)
    if not plate_candidate:
        text_no_phones = _PHONE_RE.sub(" ", joined_blob)
        plate_candidate = _clean_plate_strict(_norm_plate(text_no_phones))
    if plate_candidate:
        out["vehicle_hint"] = plate_candidate

    plate_info = decode_indian_plate(
        plate_candidate,
        plate_color=_clean_str(out.get("plate_color"), 30),
        fuel_signals=fuel_signals,
    )
    if plate_info["rto_state"] and not _clean_str(out.get("rto_state")):
        out["rto_state"] = plate_info["rto_state"]
    if plate_info["rto_office"] and not _clean_str(out.get("rto_office")):
        out["rto_office"] = plate_info["rto_office"]
    if plate_info["plate_color"] and not _clean_str(out.get("plate_color")):
        out["plate_color"] = plate_info["plate_color"]
    if plate_info["plate_series_type"] and not _clean_str(out.get("plate_series_type")):
        out["plate_series_type"] = plate_info["plate_series_type"]
    if plate_info["inferred_ownership"] and not _clean_str(out.get("ownership_type_hint")):
        out["ownership_type_hint"] = plate_info["inferred_ownership"]

    # 2. If receipt/bill/DL, defer to local bill/DL enrichment
    m_type = str(out.get("meter_type") or "unknown").strip().lower()
    asset_kind = str(out.get("detected_asset_kind") or "").strip().lower()

    if exp == "vehicle" and m_type in {"unknown", "hour_meter", "odometer"}:
        m_type = "vehicle"
        asset_kind = "vehicle"
    elif exp == "implement" and m_type == "unknown":
        m_type = "implement"
        asset_kind = "implement"

    if m_type in {"expense_bill", "driver_license"} or exp in {"expense_bill", "driver_license"}:
        text_parsed = parse_trams_ocr_text(f"{det_text}\n{raw_hint}".strip(), expected_kind=exp, vehicle_hint=plate_candidate)
        for k, v in text_parsed.items():
            if v is not None and v != "" and v != [] and not out.get(k):
                out[k] = v
        out.setdefault("missing_fields", [])
        out.setdefault("per_image_notes", notes_list[:6])
        out["fuel_signals"] = fuel_signals[:6]
        return out

    # 3. Match Indian Model Spec KB + Brand + Implement rules (boundary-aware & phone-stripped!)
    low_no_phone = _PHONE_RE.sub(" ", low)
    kb_hit = match_model_kb(joined_blob)
    matched_brand_rule = None
    for kws, brand, cat, vtype, sup_impl, def_fuel in _VEHICLE_BRAND_RULES:
        if any(_kw_match(low_no_phone, kw) for kw in kws):
            matched_brand_rule = (brand, cat, vtype, sup_impl, def_fuel)
            break

    matched_impl_rule = None
    for kws, master_cat, def_name, compat_vt in _IMPLEMENT_RULES:
        if any(_kw_match(low_no_phone, kw) for kw in kws):
            matched_impl_rule = (master_cat, def_name, compat_vt)
            break
    # Also recognize standalone "spring" only when paired with farm/implement words (never "suspension spring")
    if not matched_impl_rule and _kw_match(low_no_phone, "spring") and any(
        _kw_match(low_no_phone, fw) for fw in ("cultivator", "kalappai", "tyne", "tine", "harrow", "plough")
    ):
        matched_impl_rule = ("Spring Cultivator", "Spring Loaded Cultivator", "Tractor")
    # Preserve exact tyne count (e.g. 3, 5, 7, 9, 11, 13) inside implement name hint
    tyne_count = _extract_tyne_count(low_no_phone)

    if _clean_str(out.get("brand_hint")):
        out["brand_hint"] = _strip_bumper_slogans(_clean_str(out.get("brand_hint")))
    if _clean_str(out.get("model_hint")):
        out["model_hint"] = _strip_bumper_slogans(_clean_str(out.get("model_hint")))

    if m_type == "unknown":
        if exp == "implement" or (matched_impl_rule and not matched_brand_rule and not kb_hit):
            m_type = "implement"
            asset_kind = "implement"
        elif kb_hit or matched_brand_rule or plate_candidate:
            m_type = "vehicle"
            asset_kind = "vehicle"

    if m_type == "vehicle" or asset_kind == "vehicle":
        out["meter_type"] = "vehicle"
        out["detected_asset_kind"] = "vehicle"

        if kb_hit:
            out["brand_hint"] = _clean_str(out.get("brand_hint")) or kb_hit["brand"]
            out["model_hint"] = _clean_str(out.get("model_hint")) or kb_hit["model"]
            out["vehicle_category_hint"] = _clean_str(out.get("vehicle_category_hint")) or kb_hit["cat"]
            out["vehicle_type_hint"] = _clean_str(out.get("vehicle_type_hint")) or kb_hit["type"]
            if out.get("supports_implements_hint") is None:
                out["supports_implements_hint"] = kb_hit["impl"]
            if out.get("top_speed_hint") is None:
                out["top_speed_hint"] = kb_hit["speed"]
            out["typical_power_or_capacity"] = _clean_str(out.get("typical_power_or_capacity")) or kb_hit["power"]
            out["service_interval_hint"] = _clean_str(out.get("service_interval_hint")) or kb_hit["service"]

        if matched_brand_rule:
            brand, cat, vtype, sup_impl, def_fuel = matched_brand_rule
            if not _clean_str(out.get("brand_hint")):
                out["brand_hint"] = brand
            if not _clean_str(out.get("vehicle_category_hint")):
                out["vehicle_category_hint"] = cat
            if not _clean_str(out.get("vehicle_type_hint")):
                out["vehicle_type_hint"] = vtype
            if out.get("supports_implements_hint") is None:
                out["supports_implements_hint"] = sup_impl

        vtype_low = str(out.get("vehicle_type_hint") or "").lower()
        if not _clean_str(out.get("vehicle_type_hint")) and "tractor" in low:
            out["vehicle_type_hint"] = "Tractor"
            out["vehicle_category_hint"] = out.get("vehicle_category_hint") or "Tractor"

        # Resolve single or joined fuel combination (Green EV plate overrides generic default!)
        explicit_or_text_fuel = normalize_fuel_combination(
            _clean_str(out.get("fuel_type_hint")),
            fuel_signals=fuel_signals,
            context_text=joined_blob,
            plate_color=_clean_str(out.get("plate_color")),
        )
        if explicit_or_text_fuel:
            out["fuel_type_hint"] = explicit_or_text_fuel
        elif kb_hit:
            out["fuel_type_hint"] = kb_hit["fuel"]
        elif matched_brand_rule:
            out["fuel_type_hint"] = matched_brand_rule[4]
        elif plate_info["inferred_fuel_from_plate"]:
            out["fuel_type_hint"] = plate_info["inferred_fuel_from_plate"]
        else:
            out["fuel_type_hint"] = "Diesel" if vtype_low in {"tractor", "lorry", "backhoe loader", "excavator"} else None

        if out.get("supports_implements_hint") is None:
            out["supports_implements_hint"] = "tractor" in (vtype_low or low)
        if not _clean_str(out.get("ownership_type_hint")):
            out["ownership_type_hint"] = "Own"
        if not _clean_str(out.get("document_title")):
            parts = [p for p in [out.get("brand_hint"), out.get("model_hint"), out.get("vehicle_hint")] if _clean_str(p)]
            out["document_title"] = " ".join(parts) if parts else "New Fleet Vehicle"

    elif m_type == "implement" or asset_kind == "implement":
        out["meter_type"] = "implement"
        out["detected_asset_kind"] = "implement"
        if matched_impl_rule:
            master_cat, def_name, compat_vt = matched_impl_rule
            if not _clean_str(out.get("implement_category_hint")):
                out["implement_category_hint"] = master_cat
            if not _clean_str(out.get("implement_name_hint")):
                out["implement_name_hint"] = f"{tyne_count} Tyne {def_name}" if (tyne_count and master_cat in {"Kalappai", "Spring Cultivator"}) else def_name
            elif tyne_count and master_cat in {"Kalappai", "Spring Cultivator"} and "tyne" not in str(out.get("implement_name_hint")).lower() and "tine" not in str(out.get("implement_name_hint")).lower():
                out["implement_name_hint"] = f"{tyne_count} Tyne {_clean_str(out.get('implement_name_hint'))}"
            if not _clean_str(out.get("vehicle_type_hint")):
                out["vehicle_type_hint"] = compat_vt
        if not _clean_str(out.get("vehicle_type_hint")):
            out["vehicle_type_hint"] = "Tractor"
        if not _clean_str(out.get("ownership_type_hint")):
            out["ownership_type_hint"] = "Own"
        if not _clean_str(out.get("document_title")):
            out["document_title"] = _first_present(out.get("implement_name_hint"), out.get("implement_category_hint"), "New Implement Asset")

    else:
        text_parsed = parse_trams_ocr_text(f"{det_text}\n{raw_hint}".strip(), expected_kind=exp, vehicle_hint=plate_candidate)
        for k, v in text_parsed.items():
            if v is not None and v != "" and v != [] and (not out.get(k) or (k == "meter_type" and out.get(k) == "unknown")):
                out[k] = v
        if not out.get("detected_asset_kind"):
            out["detected_asset_kind"] = "meter"
        if matched_brand_rule and not _clean_str(out.get("brand_hint")):
            out["brand_hint"] = matched_brand_rule[0]

    warnings = [str(w).strip() for w in (out.get("warnings") or []) if isinstance(w, str) and w.strip()]
    if plate_info["is_clipped_partial"]:
        warn_msg = f"State prefix clipped on bumper plate ('{plate_candidate}') — verify full plate (e.g. TN{plate_candidate})."
        if warn_msg not in warnings:
            warnings.append(warn_msg)

    missing: list[str] = []
    final_kind = str(out.get("detected_asset_kind") or m_type).lower()
    if final_kind == "vehicle":
        if not _clean_str(out.get("vehicle_hint")) or plate_info["is_clipped_partial"]:
            missing.append("Vehicle Number (Registration Plate)")
        if not _clean_str(out.get("vehicle_category_hint")):
            missing.append("Vehicle Category")
        if not _clean_str(out.get("vehicle_type_hint")):
            missing.append("Vehicle Type")
        if not _clean_str(out.get("brand_hint")):
            missing.append("Brand")
        if not _clean_str(out.get("fuel_type_hint")):
            missing.append("Fuel Type")
    elif final_kind == "implement":
        if not _clean_str(out.get("implement_category_hint")):
            missing.append("Implement Category / Master")
        if not _clean_str(out.get("implement_name_hint")):
            missing.append("Implement Name")
    elif final_kind in {"hour_meter", "odometer", "fuel_gauge", "meter"}:
        if out.get("reading_value") is None:
            missing.append("Meter Reading")
        if not _clean_str(out.get("vehicle_hint")):
            missing.append("Vehicle Selection")

    out["missing_fields"] = missing
    out["warnings"] = warnings[:6]
    out["per_image_notes"] = notes_list[:6]
    out["fuel_signals"] = fuel_signals[:6]

    try:
        idx = int(out.get("primary_image_index") or 0)
    except (TypeError, ValueError):
        idx = 0
    out["primary_image_index"] = max(0, min(max(0, image_count - 1), idx))
    return out
