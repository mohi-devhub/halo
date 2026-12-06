"""Generate original integer-answer prompts for reasoning replay and math development."""

import random

RETURN_INTEGER = " Respond with just the integer."
TEACHER_SEED = 902_301
MATH_DEV_SEED = 902_302
TEACHER_CANDIDATES = 1_440
MATH_DEV_ROWS = 100
ARITHMETIC_FAMILIES = ("inventory", "capacity", "duration", "measurement", "funding", "fraction")
GENERAL_FAMILIES = ("dependency", "schedule", "ranking")
DEV_FAMILIES = ("parcels", "units", "travel", "ledger", "proportion")


def _arithmetic(family: str, rng: random.Random) -> tuple[str, int]:
    count, batch, extra = rng.randint(32, 550), rng.randint(3, 14), rng.randint(4, 27)
    match family:
        case "inventory":
            return (
                f"An aviary starts the week with {count} tags for bird enclosures. A delivery adds {batch} packs "
                f"that contain {extra} tags apiece. Two of those packs are sent back unopened. How many tags does "
                "the aviary have after the return?",
                count + (batch - 2) * extra,
            )
        case "capacity":
            return (
                f"The dispatch area sorts {batch} shipments of {count} empty jars. It fills boxes with {batch} "
                f"jars each, then transfers {extra} filled boxes to another building. How many filled boxes "
                "remain in the dispatch area?",
                count - extra,
            )
        case "duration":
            return (
                f"A lab conveyor moves {count * 3} trays in one hour at a constant rate. It runs for {batch} hours "
                "followed by another 20 minutes. How many trays move during this run?",
                count * (3 * batch + 1),
            )
        case "measurement":
            return (
                f"A warehouse has {batch} kilograms of packing pellets. Another shipment adds {count} grams, "
                f"and the staff spends {extra * 9} grams on padding. How many grams remain?",
                1000 * batch + count - extra * 9,
            )
        case "funding":
            return (
                f"A sports association has {count} dollars in reserve. The {batch} members of a committee each "
                f"pay {extra} dollars into the reserve. The committee pays a single {extra * 2}-dollar permit fee "
                "from that reserve. How many dollars are in reserve afterward?",
                count + batch * extra - 2 * extra,
            )
        case "fraction":
            return (
                f"An archive receives {count * 5} photographs. One fifth are put in a display case and {extra} "
                "of the remaining photographs are loaned out. How many photographs are neither displayed nor on loan?",
                4 * count - extra,
            )
    raise ValueError(f"Unknown arithmetic family {family}.")


def _general_reasoning(family: str, rng: random.Random) -> tuple[str, int]:
    first, second, last = rng.sample(range(4, 42), 3)
    match family:
        case "dependency":
            return (
                f"Two tasks start together at minute zero. Task A takes {first} minutes and task B takes {second} "
                f"minutes. Task C starts once both have finished and takes {last} additional minutes. What minute "
                "does task C finish?",
                max(first, second) + last,
            )
        case "schedule":
            period, start, day = rng.randint(3, 15), rng.randint(2, 23), rng.randint(3, 11)
            return (
                f"A bakery runs inspections on day {start} and every {period} days thereafter. A second bakery "
                f"inspection team arrives on day {start + day * period + 1}. How many inspections have taken place "
                "at the first bakery before the second team arrives?",
                day + 1,
            )
        case "ranking":
            numbers = rng.sample(range(10, 99), 5)
            place = rng.randint(2, 4)
            return (
                f"The five scorecards in a debate read {', '.join(map(str, numbers))}. The organizers rank them "
                f"from highest to lowest, with the highest in place 1. What score is in place {place}?",
                sorted(numbers, reverse=True)[place - 1],
            )
    raise ValueError(f"Unknown general reasoning family {family}.")


def _development(family: str, rng: random.Random) -> tuple[str, int]:
    count, batch, extra = rng.randint(41, 510), rng.randint(4, 18), rng.randint(5, 19)
    match family:
        case "parcels":
            return (
                f"Before noon a roadside shop holds {count * batch} parcels. A driver can fit exactly {batch} "
                f"parcels on each completed delivery run. After removing {extra} full loads, how many full loads "
                "could still be filled?",
                count - extra,
            )
        case "units":
            return (
                f"A cable drum is labelled {batch} metres. An installer splices on a piece of {count} centimetres "
                f"and trims {extra} centimetres off the assembly. Give the resulting length in centimetres.",
                100 * batch + count - extra,
            )
        case "travel":
            return (
                f"A service boat travels at {2 * count} metres per minute for {batch} full minutes and another "
                "30 seconds. How far does it travel in metres at the same speed?",
                count * (2 * batch + 1),
            )
        case "ledger":
            return (
                f"The opening cash balance of a market stall is {count} dollars. Its next {batch} orders each "
                f"bring in {extra} dollars, and the stall refunds the value of exactly one order. What is the closing "
                "cash balance in dollars?",
                count + (batch - 1) * extra,
            )
        case "proportion":
            return (
                f"From {3 * count} tasting spoons delivered to an exhibition, the caterer allocates one third to "
                f"an evening booking and uses {extra} of the rest. How many spoons are still available for the current event?",
                2 * count - extra,
            )
    raise ValueError(f"Unknown arithmetic development family {family}.")


def build_prompt_candidates(*, development: bool, limit: int) -> list[dict]:
    """Generate a repeatable pool with fresh parameter draws and distinct prompt text."""
    rng = random.Random(MATH_DEV_SEED if development else TEACHER_SEED)
    builders = (
        [(_development, family) for family in DEV_FAMILIES]
        if development
        else [(_arithmetic, family) for family in ARITHMETIC_FAMILIES]
        + [(_general_reasoning, family) for family in GENERAL_FAMILIES]
    )
    rows, emitted = [], set()
    for index in range(limit):
        build, family = builders[index % len(builders)]
        passage, answer = build(family, rng)
        if passage in emitted:
            continue
        emitted.add(passage)
        rows.append(
            {
                "kind": "math",
                "family": family,
                "index": index,
                "record_id": f"gate9c-{'dev' if development else 'teacher'}-{index:05}",
                "prompt": passage + RETURN_INTEGER,
                "gold": answer,
            }
        )
    return rows
