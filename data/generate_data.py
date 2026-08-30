"""
generate_data.py
-----------------
Generates a synthetic-but-realistic dataset of Indian group trip costs
for Kharcho's cost prediction model.

Design notes (why the numbers look like this):

- Every destination is assigned a "tier" and a cost multiplier. Budget
  weekend-trip spots (Rishikesh, Pushkar, Hampi...) sit around 0.75-1.0x,
  popular mid-range spots (Goa, Manali, Jaipur...) sit around 1.0-1.3x,
  and premium/harder-to-reach spots (Ladakh, Kashmir, Andaman,
  Spiti...) sit around 1.4-1.9x. This mirrors real-world Indian travel
  pricing where remoteness, permits, flight monopolies and seasonal
  demand push costs up.

- Costs are NOT computed with one clean linear formula. Each category
  (transport / accommodation / food / activities) has its own base
  logic (per-person vs per-room vs per-vehicle), gets multiplied by
  destination tier and season factors, and then has Gaussian noise
  injected on top, plus a small amount of category cross-talk (e.g.
  fancier accommodation nudges food cost up a bit) so the categories
  aren't independent of each other in an unrealistic way.

- Everything is clipped to sane positive ranges and rounded to the
  nearest 10 rupees, the way real trip costs get quoted.
"""

import numpy as np
import pandas as pd

RNG_SEED = 42
N_ROWS = 5000

# ---------------------------------------------------------------------
# Destination catalogue: name -> (tier_label, tier_multiplier)
# Multiplier scales ALL categories up/down to reflect how expensive a
# destination generally is to visit from a typical Indian metro.
# ---------------------------------------------------------------------
DESTINATIONS = {
    # Budget tier (~0.75 - 1.0x) - easy weekend/backpacker spots
    "Rishikesh": ("Budget", 0.80),
    "Pushkar": ("Budget", 0.78),
    "Hampi": ("Budget", 0.82),
    "Gokarna": ("Budget", 0.85),
    "Mount Abu": ("Budget", 0.88),
    "Amritsar": ("Budget", 0.83),
    "Varanasi": ("Budget", 0.80),
    "Pondicherry": ("Budget", 0.92),
    "Bhopal": ("Budget", 0.78),
    "Chikmagalur": ("Budget", 0.90),
    "Wayanad": ("Budget", 0.95),
    "Jibhi": ("Budget", 0.90),

    # Mid tier (~1.0 - 1.3x) - the classic popular trip destinations
    "Goa": ("Mid", 1.15),
    "Manali": ("Mid", 1.10),
    "Shimla": ("Mid", 1.08),
    "Udaipur": ("Mid", 1.20),
    "Jaipur": ("Mid", 1.10),
    "Mysore": ("Mid", 1.05),
    "Ooty": ("Mid", 1.05),
    "Kodaikanal": ("Mid", 1.08),
    "Munnar": ("Mid", 1.12),
    "Alleppey": ("Mid", 1.18),
    "Darjeeling": ("Mid", 1.15),
    "Coorg": ("Mid", 1.10),
    "Jodhpur": ("Mid", 1.12),
    "Nainital": ("Mid", 1.05),
    "Mahabaleshwar": ("Mid", 1.15),

    # Premium / high-cost tier (~1.4 - 1.9x) - remote, permit-heavy,
    # flight-dependent or high seasonal-demand destinations
    "Leh-Ladakh": ("Premium", 1.75),
    "Srinagar": ("Premium", 1.55),
    "Gulmarg": ("Premium", 1.65),
    "Gangtok": ("Premium", 1.45),
    "Shillong": ("Premium", 1.50),
    "Spiti Valley": ("Premium", 1.80),
    "Andaman Islands": ("Premium", 1.90),
    "Coorg Wildlife Resort Belt": ("Premium", 1.40),
    "Tawang": ("Premium", 1.85),
    "Dharamshala": ("Premium", 1.30),
}

TRANSPORT_MODES = ["Flight", "Train", "Bus", "Car", "Bike"]
ACCOMMODATION_TYPES = ["Budget Hostel", "3 Star Hotel", "4 Star Hotel", "Resort", "Homestay"]
SEASONS = ["Summer", "Winter", "Monsoon"]

# Season affects accommodation/activities demand pricing.
# Winter = peak holiday season (Dec/Jan) -> pricier.
# Summer = school holidays, also fairly high demand.
# Monsoon = off-season for most destinations -> discounts (except
# a few monsoon-friendly hill/backwater spots, which we approximate away
# for simplicity since this is a general-purpose model).
SEASON_FACTOR = {
    "Summer": 1.05,
    "Winter": 1.12,
    "Monsoon": 0.88,
}

# Per-room-per-night base price (INR) by accommodation type
ACCOMMODATION_BASE = {
    "Budget Hostel": 650,
    "Homestay": 2100,
    "3 Star Hotel": 3200,
    "4 Star Hotel": 6200,
    "Resort": 9500,
}

# How much each accommodation type nudges food costs up (people staying
# in resorts tend to eat in-house / pricier restaurants more often)
ACCOMMODATION_FOOD_FACTOR = {
    "Budget Hostel": 0.85,
    "Homestay": 0.95,
    "3 Star Hotel": 1.05,
    "4 Star Hotel": 1.20,
    "Resort": 1.45,
}


def sample_transport_cost(rng, mode, group_size, duration_days, tier_mult):
    """Transport is mostly a per-trip (not per-day) cost for public modes,
    and a per-day fuel/rental cost for self-driven modes."""
    if mode == "Flight":
        per_person = rng.normal(6200, 1400) * tier_mult
        total = per_person * group_size
    elif mode == "Train":
        per_person = rng.normal(1900, 500) * tier_mult
        total = per_person * group_size
    elif mode == "Bus":
        per_person = rng.normal(1250, 350) * tier_mult
        total = per_person * group_size
    elif mode == "Car":
        # self-drive/rental: fixed rental+fuel-to-destination + per-day fuel/parking
        fixed = rng.normal(2800, 700) * tier_mult
        daily = rng.normal(1300, 350) * duration_days
        total = fixed + daily
    else:  # Bike
        fixed = rng.normal(1100, 350) * tier_mult
        daily = rng.normal(650, 200) * duration_days
        total = fixed + daily

    total = max(total, 400)
    return total


def sample_accommodation_cost(rng, acc_type, group_size, duration_days, tier_mult, season):
    rooms_needed = max(1, int(np.ceil(group_size / 2)))
    base_price = ACCOMMODATION_BASE[acc_type]
    noisy_price = rng.normal(base_price, base_price * 0.14)
    season_mult = SEASON_FACTOR[season]
    total = rooms_needed * duration_days * noisy_price * tier_mult * season_mult
    total = max(total, 300 * duration_days)
    return total


def sample_food_cost(rng, acc_type, group_size, duration_days, tier_mult, season):
    base_per_person_per_day = rng.normal(650, 130)
    acc_factor = ACCOMMODATION_FOOD_FACTOR[acc_type]
    season_mult = 1.0 + (SEASON_FACTOR[season] - 1.0) * 0.4  # food less season-sensitive than lodging
    total = base_per_person_per_day * group_size * duration_days * tier_mult * acc_factor * season_mult
    total = max(total, 150 * group_size * duration_days)
    return total


def sample_activities_cost(rng, group_size, duration_days, tier_mult, season):
    base_per_person_per_day = rng.normal(550, 200)
    # premium destinations lean much harder into paid activities
    # (permits, adventure sports, boat rides, guided treks, etc.)
    tier_amplified = tier_mult ** 1.6
    season_mult = SEASON_FACTOR[season] ** 0.8
    total = base_per_person_per_day * group_size * duration_days * tier_amplified * season_mult
    total = max(total, 0)
    return total


def generate_dataset(n_rows=N_ROWS, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    dest_names = list(DESTINATIONS.keys())

    rows = []
    for _ in range(n_rows):
        destination = rng.choice(dest_names)
        tier_label, tier_mult = DESTINATIONS[destination]

        duration_days = int(np.clip(rng.poisson(5) + 1, 2, 21))
        group_size = int(np.clip(rng.poisson(3) + 1, 1, 15))
        transport_mode = rng.choice(TRANSPORT_MODES, p=[0.28, 0.22, 0.22, 0.20, 0.08])
        accommodation_type = rng.choice(
            ACCOMMODATION_TYPES, p=[0.22, 0.28, 0.20, 0.15, 0.15]
        )
        season = rng.choice(SEASONS, p=[0.38, 0.38, 0.24])

        transport_cost = sample_transport_cost(rng, transport_mode, group_size, duration_days, tier_mult)
        accommodation_cost = sample_accommodation_cost(
            rng, accommodation_type, group_size, duration_days, tier_mult, season
        )
        food_cost = sample_food_cost(rng, accommodation_type, group_size, duration_days, tier_mult, season)
        activities_cost = sample_activities_cost(rng, group_size, duration_days, tier_mult, season)

        # small overall noise term to simulate misc/incidental spend
        misc = rng.normal(0, 0.03) * (transport_cost + accommodation_cost + food_cost + activities_cost)
        total_cost = transport_cost + accommodation_cost + food_cost + activities_cost + misc
        total_cost = max(total_cost, 1000)

        def r10(x):
            return float(np.round(x / 10.0) * 10)

        rows.append(
            {
                "destination": destination,
                "destination_tier": tier_label,
                "duration_days": duration_days,
                "group_size": group_size,
                "transport_mode": transport_mode,
                "accommodation_type": accommodation_type,
                "season": season,
                "transport_cost": r10(transport_cost),
                "accommodation_cost": r10(accommodation_cost),
                "food_cost": r10(food_cost),
                "activities_cost": r10(activities_cost),
                "total_cost": r10(total_cost),
            }
        )

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/trip_costs.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df.describe(include="all").T)
