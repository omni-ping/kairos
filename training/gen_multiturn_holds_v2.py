#!/usr/bin/env python3
"""
Generate 100% commercial-clean (Apache-2.0) synthetic multi-turn slot-completion &
conversational hold/completion minimal pairs for Kairos TurnNet v2.1-Text.

Key anti-shortcut design:
  - Minimal-pair contrast: the SAME surface user phrase appears as BOTH `eot=0` (HOLD)
    when the assistant asked an open/slot question AND `eot=1` (COMPLETE) when the
    assistant asked a yes/no or matching-length confirmation question.
  - Real causal-ASR formatting: includes hyphenated digits ("9-0-0-0-1", "443-808"),
    comma-separated spelling ("C, H, A, R, L, A, S"), hyphenated spelling ("C-H-A-R"),
    4-of-5-digit ZIP holds ("zip code 6061"), "city, state" holds with ZIP pending,
    partial vs complete dates/expirations/DOBs ("June, 2028" vs "June 15th, 2028"),
    and 150+ diverse surnames.
  - Strict template-family & entity disjoint train/dev split (held-out phrasings & entities
    in dev so dev AUC genuinely measures generalization, never template memorization).
  - Strictly `label_ign=0, mask_ign=0` (EOT-only; never contaminates IGNORE!).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Sam", "Jamie", "Casey", "Riley", "Avery", "Quinn",
    "David", "Sarah", "Michael", "Emily", "Daniel", "Rachel", "Chris", "Hannah", "Kevin", "Lauren",
    "Brian", "Megan", "Carlos", "Sofia", "Raj", "Priya", "Marcus", "Elena", "Liam", "Chloe",
    "Noah", "Maya", "Ethan", "Olivia", "Lucas", "Grace", "Ben", "Claire", "Nathan", "Zoe",
    "Heather", "Mary", "Helen", "Cynthia", "Robert", "Patricia", "James", "Jennifer", "William", "Linda",
    "Richard", "Barbara", "Joseph", "Susan", "Charles", "Jessica", "Thomas", "Karen", "Steven", "Nancy",
    "Andrew", "Lisa", "Joshua", "Betty", "Kenneth", "Sandra", "Paul", "Ashley", "Mark", "Kimberly",
    "Donald", "Donna", "George", "Carol", "Edward", "Michelle", "Ronald", "Amanda", "Timothy", "Melissa",
    "Jason", "Deborah", "Jeffrey", "Stephanie", "Ryan", "Rebecca", "Jacob", "Sharon", "Gary", "Laura",
    "Nicholas", "Eric", "Jonathan", "Stephen", "Larry", "Justin", "Scott", "Brandon", "Benjamin", "Samuel",
]
LAST_NAMES = [
    "Miller", "Davis", "Garcia", "Wilson", "Anderson", "Thomas", "Moore", "Jackson", "Martin", "Lee",
    "Perez", "Thompson", "White", "Harris", "Clark", "Lewis", "Walker", "Hall", "Young", "Allen",
    "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores", "Green", "Adams", "Nelson",
    "Baker", "Rivera", "Campbell", "Mitchell", "Carter", "Roberts", "Gomez", "Phillips", "Evans", "Turner",
    "Diaz", "Parker", "Cruz", "Edwards", "Collins", "Reyes", "Stewart", "Morris", "Morales", "Murphy",
    "Cook", "Rogers", "Gutierrez", "Ortiz", "Morgan", "Cooper", "Peterson", "Bailey", "Reed", "Kelly",
    "Howard", "Ramos", "Kim", "Cox", "Ward", "Richardson", "Watson", "Brooks", "Chavez", "Wood",
    "Bennett", "Gray", "Mendoza", "Ruiz", "Hughes", "Price", "Alvarez", "Castillo", "Sanders", "Patel",
    "Myers", "Long", "Ross", "Foster", "Jimenez", "Powell", "Jenkins", "Perry", "Russell", "Sullivan",
    "Bell", "Coleman", "Butler", "Henderson", "Barnes", "Gonzales", "Fisher", "Vasquez", "Simmons", "Romero",
    "Jordan", "Patterson", "Alexander", "Hamilton", "Graham", "Reynolds", "Griffin", "Wallace", "Moreno", "West",
    "Cole", "Hayes", "Bryant", "Herrera", "Gibson", "Ellis", "Tran", "Medina", "Aguilar", "Stevens",
    "Murray", "Ford", "Castro", "Marshall", "Owens", "Harrison", "Fernandez", "McDonald", "Woods", "Washington",
    "Kennedy", "Wells", "Vargas", "Henry", "Chen", "Freeman", "Webb", "Tucker", "Guzman", "Burns",
    "Crawford", "Olson", "Simpson", "Porter", "Hunter", "Gordon", "Mendez", "Silva", "Shaw", "Snyder",
    "Mason", "Dixon", "Munoz", "Hunt", "Hicks", "Holmes", "Palmer", "Wagner", "Black", "Robertson",
]
STREETS = [
    "Oak Street", "Maple Avenue", "Cedar Lane", "Pine Road", "Elm Drive", "Park Boulevard",
    "Lakeview Terrace", "Sunset Way", "Highland Avenue", "River Road", "Main Street", "Willow Court",
    "Meadow Lane", "Forest Drive", "Hillcrest Road", "Spring Street", "Valley View Drive",
    "Birchwood Lane", "Chestnut Street", "Harbor Boulevard", "Sycamore Avenue", "Ridgeway Drive",
    "Walnut Street", "Washington Avenue", "Lincoln Road", "Jefferson Drive", "Madison Lane", "Franklin Court",
    "Cherry Street", "Magnolia Boulevard", "Cypress Way", "Aspen Drive", "Spruce Lane", "Redwood Avenue",
]
CITIES = [
    ("Austin", "Texas", "TX", "78701"), ("Seattle", "Washington", "WA", "98101"),
    ("Denver", "Colorado", "CO", "80202"), ("Chicago", "Illinois", "IL", "60614"),
    ("Boston", "Massachusetts", "MA", "02108"), ("Portland", "Oregon", "OR", "97204"),
    ("Atlanta", "Georgia", "GA", "30303"), ("Miami", "Florida", "FL", "33131"),
    ("Phoenix", "Arizona", "AZ", "85004"), ("Nashville", "Tennessee", "TN", "37201"),
    ("Raleigh", "North Carolina", "NC", "27601"), ("San Diego", "California", "CA", "92101"),
    ("Los Angeles", "California", "CA", "90001"), ("Houston", "Texas", "TX", "77002"),
    ("Minneapolis", "Minnesota", "MN", "55401"), ("Columbus", "Ohio", "OH", "43215"),
    ("Charlotte", "North Carolina", "NC", "28202"), ("Salt Lake City", "Utah", "UT", "84101"),
    ("Philadelphia", "Pennsylvania", "PA", "19103"), ("Detroit", "Michigan", "MI", "48226"),
]
EMAIL_DOMAINS = [
    "gmail dot com", "yahoo dot com", "outlook dot com", "icloud dot com", "proton dot me",
    "workmail dot org", "gmail.com", "outlook.com", "yahoo.com", "hotmail.com",
]
FILLERS = ["", "", "", "uh ", "um ", "yeah ", "so ", "okay ", "sure ", "sorry ", "wait "]
ACK_PHRASES = [
    "Yeah sure", "Yes of course", "Sure thing", "Okay", "Sounds good", "Alright",
    "Yeah one second", "Sure let me check", "Okay let me pull that up", "Yes right here",
    "Uh yeah sure", "Hold on one moment", "Let's see", "Okay so",
]

# Held-out dev questions (strictly disjoint phrasings from train!)
YESNO_TRAIN = [
    "Would you like me to go ahead and submit that request?",
    "Does that time work for your appointment?",
    "Should I proceed with the standard shipping option?",
    "Would you like to keep the extra toppings on that order?",
    "Is it okay if I send the confirmation to your email on file?",
    "Would you like to proceed with rebooking that flight?",
    "Does everything on your order look right so far?",
    "Would you like me to schedule a technician for tomorrow morning?",
]
YESNO_DEV = [
    "Shall I apply the discount code to your cart?",
    "Do you want me to save this card for future orders?",
    "Would you like me to email a copy of the invoice right now?",
]

SLOT_TRAIN = {
    "phone": [
        "Could you please give me your ten-digit phone number?",
        "What is the best phone number to reach you at?",
        "Can I get your callback number please?",
    ],
    "ssn4": [
        "Could you provide the last four digits of your account PIN for verification?",
        "Can you verify the last four digits of your Social Security number?",
    ],
    "order_id": [
        "Could you tell me your six-digit order number?",
        "What is the confirmation code on your receipt?",
    ],
    "zip": [
        "What is the five-digit zip code for your billing address?",
        "Could you confirm your zip code please?",
    ],
    "date": [
        "What is your date of birth including month, day, and year?",
        "Could you give me the full expiration date on the card?",
        "What full date would you like to schedule the appointment for?",
    ],
    "address": [
        "Could I get your full delivery address including city, state, and zip code?",
        "What is the shipping address you'd like this sent to?",
    ],
    "email": [
        "Could you please confirm your email address?",
        "What email address should I send the receipt to?",
    ],
    "spelling": [
        "Could you spell your last name for me please?",
        "Can you spell out your full name letter by letter?",
    ],
    "open_greet": [
        "Good morning, Summit Hotel, this is {agent}. How may I assist you today?",
        "Thank you for calling Apex Support, my name is {agent}. How can I help you?",
        "Hi, this is {agent} from Valley Clinic. What can I help you with today?",
    ],
}
SLOT_DEV = {
    "phone": ["May I have your ten-digit telephone number to put on file?"],
    "ssn4": ["Please give me the four-digit security code sent to your phone."],
    "order_id": ["Can you read me the six-digit reference number on your invoice?"],
    "zip": ["Please share your five-digit postal zip code."],
    "date": ["Please provide the complete month, day, and year for your birth date."],
    "address": ["Just to confirm, what is your complete street address, city, state, and zip?"],
    "email": ["Which email address should we attach to your reservation?"],
    "spelling": ["Could you spell that surname out for me one letter at a time?"],
    "open_greet": ["Welcome to Metro Bistro, {agent} speaking. What would you like to order today?"],
}


def fmt_digits(rng: random.Random, digits: list[int]) -> str:
    mode = rng.choice(["spaced", "hyphen", "comma", "words", "joined", "mixed"])
    if mode == "spaced":
        return " ".join(str(d) for d in digits)
    if mode == "hyphen":
        return "-".join(str(d) for d in digits)
    if mode == "comma":
        return ", ".join(str(d) for d in digits)
    if mode == "words":
        return " ".join(DIGIT_WORDS[d] for d in digits)
    if mode == "joined":
        return "".join(str(d) for d in digits)
    return " ".join(DIGIT_WORDS[d] if rng.random() < 0.4 else str(d) for d in digits)


def fmt_letters(rng: random.Random, letters: str) -> str:
    mode = rng.choice(["comma", "hyphen", "spaced"])
    if mode == "comma":
        return ", ".join(letters)
    if mode == "hyphen":
        return "-".join(letters)
    return " ".join(letters)


def gen_split(rng: random.Random, split: str, n_num: int, n_slot: int, n_date: int, n_greet: int, n_mp: int) -> list[dict]:
    slot_qs = SLOT_DEV if split == "dev" else SLOT_TRAIN
    yn_qs = YESNO_DEV if split == "dev" else YESNO_TRAIN
    # Entity disjointness: dev uses last 15% of names, streets, cities
    if split == "dev":
        fnames, lnames = FIRST_NAMES[85:], LAST_NAMES[136:]
        streets, cities = STREETS[28:], CITIES[16:]
    else:
        fnames, lnames = FIRST_NAMES[:85], LAST_NAMES[:136]
        streets, cities = STREETS[:28], CITIES[:16]

    out = []

    # 1. Numeric pairs (phone, ssn4, order_id, zip including 4-of-5 ZIP holds & "zip code" prefix!)
    for _ in range(n_num):
        kind = rng.choice(["phone", "ssn4", "order_id", "zip", "zip"])
        fil = rng.choice(FILLERS)
        if kind == "phone":
            q = rng.choice(slot_qs["phone"])
            digs = [rng.randint(2, 9)] + [rng.randint(0, 9) for _ in range(9)]
            cut = rng.choice([3, 4, 5, 6, 7])
            hold_txt = f"{fil}{fmt_digits(rng, digs[:cut])}"
            if rng.random() < 0.25:
                hold_txt = f"{rng.choice(['sorry', 'wait no', 'uh'])} {fmt_digits(rng, digs[:cut])}"
            sep = rng.choice(["-", " "])
            comp_txt = f"{fil}{''.join(map(str, digs[:3]))}{sep}{''.join(map(str, digs[3:6]))}{sep}{''.join(map(str, digs[6:]))}"
            if rng.random() < 0.35:
                comp_txt = f"{fil}{fmt_digits(rng, digs[:3])} {fmt_digits(rng, digs[3:6])} {fmt_digits(rng, digs[6:])}"
        elif kind == "ssn4":
            q = rng.choice(slot_qs["ssn4"])
            digs = [rng.randint(0, 9) for _ in range(4)]
            cut = rng.choice([1, 2, 3])
            prefix = rng.choice(["", "Yes it's ", "Sure ", "They are ", "Uh "])
            hold_txt = f"{prefix}{fmt_digits(rng, digs[:cut])}"
            comp_txt = f"{prefix}{fmt_digits(rng, digs)}"
        elif kind == "order_id":
            q = rng.choice(slot_qs["order_id"])
            digs = [rng.randint(0, 9) for _ in range(6)]
            cut = rng.choice([2, 3, 4, 5])
            prefix = rng.choice(["", "It's ", "Order ", "Sure "])
            hold_txt = f"{prefix}{fmt_digits(rng, digs[:cut])}"
            comp_txt = f"{prefix}{fmt_digits(rng, digs[:3])} {fmt_digits(rng, digs[3:])}"
        else:
            q = rng.choice(slot_qs["zip"])
            digs = [rng.randint(0, 9) for _ in range(5)]
            # Explicitly include 4-of-5-digit ZIP holds ("zip code 6061", "9-0-0-0") + 2/3-digit holds!
            cut = rng.choice([2, 3, 4, 4])
            prefix = rng.choice(["", "zip code ", "the zip code is ", "it's ", "uh zip "])
            hold_txt = f"{fil}{prefix}{fmt_digits(rng, digs[:cut])}"
            comp_txt = f"{fil}{prefix}{fmt_digits(rng, digs)}"
        out.append({"split": split, "family": f"num_{kind}", "history": [{"role": "assistant", "text": q}], "text": hold_txt.strip(), "label_eot": 0})
        out.append({"split": split, "family": f"num_{kind}", "history": [{"role": "assistant", "text": q}], "text": comp_txt.strip(), "label_eot": 1})

    # 2. Address (including "city, state" holds with ZIP pending!), Email, Spelled names (comma/hyphen/spaced!)
    for _ in range(n_slot):
        kind = rng.choice(["address", "address", "email", "spelling", "spelling"])
        fil = rng.choice(FILLERS)
        if kind == "address":
            q = rng.choice(slot_qs["address"])
            num = str(rng.randint(100, 9899))
            st = rng.choice(streets)
            city, state, st_abbr, zp = rng.choice(cities)
            apt = rng.choice(["", f" apartment {rng.randint(1, 40)}", f" suite {rng.randint(100, 500)}"])
            part_mode = rng.choice(["num_only", "partial_street", "street_no_city", "city_state_no_zip", "city_state_partial_zip", "apt_dangling"])
            if part_mode == "num_only":
                hold_txt = f"{fil}{num}"
            elif part_mode == "partial_street":
                hold_txt = f"{fil}{num} {st.split()[0]}"
            elif part_mode == "street_no_city":
                hold_txt = f"{fil}{num} {st}"
            elif part_mode == "city_state_no_zip":
                hold_txt = f"{fil}{num} {st}, {city}, {rng.choice([state, st_abbr])}"
            elif part_mode == "city_state_partial_zip":
                hold_txt = f"{fil}{city}, {rng.choice([state, st_abbr])} {zp[:rng.choice([2,3,4])]}"
            else:
                hold_txt = f"{fil}{num} {st} apartment"
            zp_fmt = zp if rng.random() < 0.7 else "-".join(zp)
            comp_txt = f"{fil}{num} {st}{apt}, {city}, {rng.choice([state, st_abbr])} {zp_fmt}"
        elif kind == "email":
            q = rng.choice(slot_qs["email"])
            fn = rng.choice(fnames).lower()
            ln = rng.choice(lnames).lower()
            dom = rng.choice(EMAIL_DOMAINS)
            sep = rng.choice([" dot ", " underscore ", ".", ""])
            part_mode = rng.choice(["user_only", "dangling_at", "first_only"])
            if part_mode == "user_only":
                hold_txt = f"{fil}{fn}{sep}{ln}"
            elif part_mode == "dangling_at":
                hold_txt = f"{fil}{fn}{sep}{ln} at"
            else:
                hold_txt = f"{fil}{fn} dot"
            comp_txt = f"{fil}{fn}{sep}{ln} at {dom}"
        else:
            q = rng.choice(slot_qs["spelling"])
            ln = rng.choice(lnames).upper()
            cut = rng.randint(2, max(2, len(ln) - 1))
            hold_txt = f"{fil}{fmt_letters(rng, ln[:cut])}"
            comp_txt = f"{fil}{fmt_letters(rng, ln)}"
            if rng.random() < 0.35:
                comp_txt += f", {ln.title()}"
            # Also contrast complete spelled word when assistant asked to spell vs incomplete spelling
        out.append({"split": split, "family": f"slot_{kind}", "history": [{"role": "assistant", "text": q}], "text": hold_txt.strip(), "label_eot": 0})
        out.append({"split": split, "family": f"slot_{kind}", "history": [{"role": "assistant", "text": q}], "text": comp_txt.strip(), "label_eot": 1})

    # 3. Dates & Expirations (partial month/day/year vs complete date!)
    for _ in range(n_date):
        q = rng.choice(slot_qs["date"])
        fil = rng.choice(FILLERS)
        mo = rng.choice(MONTHS)
        day = rng.randint(1, 28)
        yr = rng.randint(1955, 2029)
        if "expiration" in q.lower():
            # Card expiration: month-only HOLD vs month + year COMPLETE
            hold_txt = f"{fil}{rng.choice([mo, f'0{rng.randint(1,9)}'])}"
            comp_txt = f"{fil}{rng.choice([f'{mo} {rng.randint(2026, 2032)}', f'{mo}, {rng.randint(2026, 2032)}', f'0{rng.randint(1,9)}/{rng.randint(26, 32)}'])}"
        else:
            # Full DOB / appointment date: month-only or month+day without year = HOLD; month+day+year = COMPLETE
            hold_mode = rng.choice(["month_only", "month_day_no_year"])
            if hold_mode == "month_only":
                hold_txt = f"{fil}{mo}"
            else:
                hold_txt = f"{fil}{mo} {day}"
            comp_txt = f"{fil}{mo} {day}, {yr}"
        out.append({"split": split, "family": "slot_date", "history": [{"role": "assistant", "text": q}], "text": hold_txt.strip(), "label_eot": 0})
        out.append({"split": split, "family": "slot_date", "history": [{"role": "assistant", "text": q}], "text": comp_txt.strip(), "label_eot": 1})

    # 4. Greeting & Ack minimal-pair contrasts
    requests = [
        "I need to reschedule my reservation to next Tuesday",
        "I'm calling to check the status of my order",
        "I'd like to book a table for four tonight at seven",
        "My internet router stopped working after the power outage",
        "I need to update the shipping address on my account",
        "Can you tell me if you have a conference room available for fifty people",
        "I'd like to cancel my subscription before the next billing cycle",
        "I received the wrong item in my package and want to exchange it",
    ]
    slot_non_greet = [q for k, qs in slot_qs.items() if k != "open_greet" for q in qs]
    for _ in range(n_greet):
        if rng.random() < 0.5:
            ack = rng.choice(ACK_PHRASES[:6])
            out.append({"split": split, "family": "contrast_ack", "history": [{"role": "assistant", "text": rng.choice(slot_non_greet)}], "text": ack, "label_eot": 0})
            out.append({"split": split, "family": "contrast_ack", "history": [{"role": "assistant", "text": rng.choice(yn_qs)}], "text": ack, "label_eot": 1})
        else:
            agent = rng.choice(fnames)
            caller = rng.choice(fnames)
            q = rng.choice(slot_qs["open_greet"]).format(agent=agent)
            greet_only = rng.choice([
                f"Hello {agent}, this is {caller}",
                f"Hi {agent}, my name is {caller}",
                f"Good morning {agent}, this is {caller}",
                f"Hey {agent}, how are you doing",
                f"Hi there, this is {caller}",
            ])
            req = rng.choice(requests)
            out.append({"split": split, "family": "greet_intent", "history": [{"role": "assistant", "text": q}], "text": greet_only, "label_eot": 0})
            out.append({"split": split, "family": "greet_intent", "history": [{"role": "assistant", "text": q}], "text": f"{greet_only}. {req}", "label_eot": 1})

    # 5. Multi-part & self-repair holds
    mp_train = [
        ("What size pizza would you like, and which toppings should we add?",
         ["I'd like a large", "Let's do medium", "Uh large thin crust"],
         ["I'd like a large with pepperoni and mushrooms", "Medium with extra cheese and olives please", "Large margherita and nothing else"]),
        ("Do you prefer a standard king or double queen, and how many nights will you be staying?",
         ["Standard king sounds great", "I'm still not sure how many nights I'll need", "Double queen works well"],
         ["Standard king for three nights starting Friday", "Double queen for two nights please", "Standard king for four nights"]),
        ("Can you tell me which item you received and which one you originally ordered?",
         ["I ordered the wireless headphones", "So I got the silver monitor instead", "I opened the box and saw the wrong keyboard"],
         ["I ordered the wireless headphones but you sent me a wired headset", "I got the silver monitor instead of the black twenty seven inch one", "I ordered size ten shoes and received size eight"]),
        ("Would you like delivery or pickup, and what time works best for you?",
         ["Delivery please", "Let's go with pickup", "Uh probably delivery"],
         ["Delivery around six thirty please", "Pickup at noon works great", "Delivery as soon as possible"]),
        ("What date would you like to move your flight to, and do you prefer morning or evening?",
         ["I'd like to move it to Thursday", "Let's check next Monday", "Maybe Friday if that's open"],
         ["Thursday morning please", "Next Monday evening works best for me", "Friday afternoon if there is a direct flight"]),
    ]
    mp_dev = [
        ("Would you like to start a return or exchange it for another model?",
         ["Uh sure why not but also I'm like", "Well I was thinking about returning it because", "So I bought this last week and"],
         ["I'd like to exchange it for the newer model please", "Let's just do a full refund to my card", "Can we swap it for the same model in black"]),
        ("Which location are you picking up from, and what name should we put on the order?",
         ["The downtown branch please", "Let's do the Oak Street location", "Probably the airport office"],
         ["The downtown branch under Alex Miller", "Oak Street location under Sarah Parker please", "Airport office and the name is Jordan Turner"]),
    ]
    mp_pool = mp_dev if split == "dev" else mp_train
    for _ in range(n_mp):
        q, holds, comps = rng.choice(mp_pool)
        fil = rng.choice(FILLERS)
        out.append({"split": split, "family": "multipart", "history": [{"role": "assistant", "text": q}], "text": f"{fil}{rng.choice(holds)}".strip(), "label_eot": 0})
        out.append({"split": split, "family": "multipart", "history": [{"role": "assistant", "text": q}], "text": f"{fil}{rng.choice(comps)}".strip(), "label_eot": 1})

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "kairos-train/data/multiturn_holds_v2.jsonl"))
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tr_rows = gen_split(rng, "train", n_num=1300, n_slot=1200, n_date=500, n_greet=900, n_mp=700)
    dev_rows = gen_split(rng, "dev", n_num=140, n_slot=130, n_date=60, n_greet=100, n_mp=70)
    rows = tr_rows + dev_rows
    rng.shuffle(rows)

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx, r in enumerate(rows):
            rec = {
                "uid": f"mtv21:{idx:05d}",
                "split": r["split"],
                "source": f"mtv21:{r['family']}",
                "history": r["history"],
                "text": r["text"],
                "label_eot": int(r["label_eot"]),
                "label_ign": 0,
                "mask_eot": 1,
                "mask_ign": 0,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Generated {len(rows)} entity/template-disjoint multi-turn pairs (train={len(tr_rows)}, dev={len(dev_rows)}) -> {out_path}")


if __name__ == "__main__":
    main()
