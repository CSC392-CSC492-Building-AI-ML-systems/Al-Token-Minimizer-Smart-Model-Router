"""Long source files for the "Long code" benchmark tests (see cases.py).

The other code tests are 1.5-3.5 KB, too small for code compaction to matter
much. These are 150-230 line files of the kind people paste whole: nested
blocks, docstrings and comments. Each Python module has one bug in one
function; the reply only has to send back that function, and the check runs
the original module with the reply's function defined after it, so the
reply's version replaces the buggy one before the unit tests run.
"""

LONG_PY_MODULES = [
    {
        "name": "order_pricing",
        "function": "volume_discount_rate",
        "fixed_line": ("if quantity > minimum:", "if quantity >= minimum:"),
        "source": '''"""Order pricing for the warehouse service.

Every order that leaves the warehouse is priced here: volume discounts per
line, coupons, shipping by weight, and provincial sales tax. The checkout
service, the invoicing job and the monthly sales report all call
price_order(), so a change here shows up on invoices the same day.

Money is handled as Decimal throughout and rounded to cents with
ROUND_HALF_UP only at the end of each step, never in between.
"""

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

# Sales tax by province, applied to the discounted subtotal plus shipping.
TAX_RATES = {
    "ON": Decimal("0.13"),
    "QC": Decimal("0.14975"),
    "BC": Decimal("0.12"),
    "AB": Decimal("0.05"),
    "NS": Decimal("0.15"),
}

# Volume discount tiers: (minimum quantity of one SKU on a line, rate).
# Listed from the largest tier down; the first tier a line reaches wins.
VOLUME_TIERS = (
    (100, Decimal("0.20")),
    (50, Decimal("0.15")),
    (10, Decimal("0.10")),
)

# Coupons: code -> (kind, amount, minimum subtotal before the coupon).
COUPONS = {
    "WELCOME10": ("percent", Decimal("0.10"), Decimal("0")),
    "BULK50": ("fixed", Decimal("50.00"), Decimal("400.00")),
    "SPRING5": ("fixed", Decimal("5.00"), Decimal("25.00")),
}

# Shipping brackets by total weight: (maximum kg, cost). Heavier ships freight.
SHIPPING_BRACKETS = (
    (Decimal("1"), Decimal("7.99")),
    (Decimal("5"), Decimal("12.99")),
    (Decimal("20"), Decimal("24.99")),
)
FREIGHT_PER_KG = Decimal("1.40")
FREE_SHIPPING_OVER = Decimal("500.00")
REMOTE_PROVINCES = {"NS"}
REMOTE_SURCHARGE = Decimal("9.00")


class PricingError(Exception):
    """Raised for orders that can't be priced (unknown province, bad quantity...)."""


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    unit_price: Decimal
    weight_kg: Decimal
    category: str = "general"


@dataclass
class OrderLine:
    product: Product
    quantity: int


@dataclass
class Order:
    order_id: str
    province: str
    lines: list = field(default_factory=list)
    coupon: str | None = None


def money(value):
    """Round a Decimal to cents, half up."""
    return Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def volume_discount_rate(quantity):
    """Return the volume discount rate for `quantity` units of one SKU.

    A line of 10 or more units gets 10% off, 50 or more gets 15%, and 100
    or more gets 20%. The minimum of each tier counts: a line of exactly
    10 units already gets 10%, exactly 50 gets 15% and exactly 100 gets
    20%. Fewer than 10 units get no volume discount.

    Args:
        quantity: units of one SKU on one order line, a positive int.

    Returns:
        The discount rate as a Decimal, e.g. Decimal("0.10").
    """
    for minimum, rate in VOLUME_TIERS:
        # A line qualifies for a tier once its quantity reaches the minimum.
        if quantity > minimum:
            return rate
    return Decimal("0")


def line_subtotal(line):
    """Price of one order line after its volume discount, rounded to cents."""
    if line.quantity <= 0:
        raise PricingError(f"{line.product.sku}: quantity must be positive, got {line.quantity}")
    base = line.product.unit_price * line.quantity
    discount = base * volume_discount_rate(line.quantity)
    return money(base - discount)


def order_weight(order):
    """Total weight of an order in kg."""
    total = Decimal("0")
    for line in order.lines:
        total += line.product.weight_kg * line.quantity
    return total


def coupon_discount(subtotal, code):
    """The amount a coupon takes off `subtotal`, never more than the subtotal.

    Unknown codes and codes whose minimum spend isn't met take nothing off;
    checkout shows its own message for those, so this doesn't raise.
    """
    if not code:
        return Decimal("0")
    coupon = COUPONS.get(code.strip().upper())
    if coupon is None:
        return Decimal("0")
    kind, amount, minimum = coupon
    if subtotal < minimum:
        return Decimal("0")
    if kind == "percent":
        return money(subtotal * amount)
    return min(amount, subtotal)


def shipping_cost(order, discounted_subtotal):
    """Shipping for an order: free over FREE_SHIPPING_OVER, else by weight.

    Orders to remote provinces pay REMOTE_SURCHARGE on top, even when the
    rest of the shipping is free, because the carrier charges it per parcel.
    """
    cost = Decimal("0")
    if discounted_subtotal <= FREE_SHIPPING_OVER:
        weight = order_weight(order)
        for maximum, bracket_cost in SHIPPING_BRACKETS:
            if weight <= maximum:
                cost = bracket_cost
                break
        else:
            # Heavier than the last bracket: freight, charged per kg.
            cost = money(weight * FREIGHT_PER_KG)
    if order.province in REMOTE_PROVINCES:
        cost += REMOTE_SURCHARGE
    return cost


def tax_for(province, amount):
    """Sales tax on `amount` for a province."""
    try:
        rate = TAX_RATES[province]
    except KeyError:
        raise PricingError(f"no tax rate for province {province!r}") from None
    return money(amount * rate)


def price_order(order):
    """Price a whole order. Returns a dict of Decimals:

        subtotal   sum of the line subtotals (after volume discounts)
        coupon     what the coupon took off
        shipping   shipping cost
        tax        sales tax on (subtotal - coupon + shipping)
        total      what the customer pays
    """
    if not order.lines:
        raise PricingError(f"order {order.order_id} has no lines")
    subtotal = sum((line_subtotal(line) for line in order.lines), Decimal("0"))
    coupon = coupon_discount(subtotal, order.coupon)
    discounted = subtotal - coupon
    shipping = shipping_cost(order, discounted)
    tax = tax_for(order.province, discounted + shipping)
    return {
        "subtotal": subtotal,
        "coupon": coupon,
        "shipping": shipping,
        "tax": tax,
        "total": discounted + shipping + tax,
    }


def validate_order(order):
    """Problems that would stop an order from being priced, as a list of strings."""
    problems = []
    if order.province not in TAX_RATES:
        problems.append(f"unknown province {order.province!r}")
    seen = set()
    for number, line in enumerate(order.lines, start=1):
        if line.quantity <= 0:
            problems.append(f"line {number}: quantity must be positive")
        if line.product.sku in seen:
            problems.append(f"line {number}: {line.product.sku} appears twice, merge the lines")
        seen.add(line.product.sku)
        if line.product.unit_price < 0:
            problems.append(f"line {number}: negative price")
    if order.coupon and order.coupon.strip().upper() not in COUPONS:
        problems.append(f"unknown coupon {order.coupon!r}")
    return problems


def sales_report(orders):
    """Revenue by province and category for the monthly report.

    Returns {province: {category: Decimal}} with line subtotals (before
    coupons, shipping and tax), skipping orders that fail validation.
    """
    report = {}
    for order in orders:
        if validate_order(order):
            continue
        by_category = report.setdefault(order.province, {})
        for line in order.lines:
            category = line.product.category
            by_category[category] = by_category.get(category, Decimal("0")) + line_subtotal(line)
    return report
''',
        "tests": '''
from decimal import Decimal as D
assert volume_discount_rate(9) == D("0")
assert volume_discount_rate(10) == D("0.10")
assert volume_discount_rate(49) == D("0.10")
assert volume_discount_rate(50) == D("0.15")
assert volume_discount_rate(100) == D("0.20")
assert volume_discount_rate(250) == D("0.20")
pen = Product("PEN-1", "Gel pen", D("2.50"), D("0.02"))
assert line_subtotal(OrderLine(pen, 10)) == D("22.50")
order = Order("A1", "ON", [OrderLine(pen, 50)])
assert price_order(order)["subtotal"] == D("106.25")
''',
    },
    {
        "name": "room_booking",
        "function": "overlaps",
        "fixed_line": (
            "return first.start <= second.end and second.start <= first.end",
            "return first.start < second.end and second.start < first.end",
        ),
        "source": '''"""Meeting room bookings for the office calendar.

Rooms are booked in whole minutes within a working day. The calendar keeps
every booking per room, rejects double bookings, finds free slots for the
"find a room" search and reports how busy each room was.

Times are datetime.datetime values in the office's local time; the booking
UI never crosses midnight, so a booking always starts and ends on one day.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

WORKDAY_START = 8  # 08:00
WORKDAY_END = 18  # 18:00
MIN_BOOKING = timedelta(minutes=15)
MAX_BOOKING = timedelta(hours=4)


class BookingError(Exception):
    """Raised when a booking can't be made (outside hours, overlap, too long...)."""


@dataclass(frozen=True)
class Room:
    name: str
    seats: int
    has_video: bool = False


@dataclass(frozen=True)
class Booking:
    room: str
    start: datetime
    end: datetime
    organizer: str
    title: str = ""

    @property
    def duration(self):
        return self.end - self.start


def overlaps(first, second):
    """Return True if two bookings of the same room overlap in time.

    Bookings are half-open intervals [start, end): a booking covers its
    start minute but not its end minute. So a meeting that ends at 10:00
    and the next one that starts at 10:00 do NOT overlap; back-to-back
    meetings in the same room are allowed and common. Two bookings overlap
    only when one starts before the other has ended.

    Both bookings are assumed to be for the same room; callers check that.
    """
    return first.start <= second.end and second.start <= first.end


def check_hours(start, end):
    """Raise BookingError unless [start, end) is a valid slot in one working day."""
    if end <= start:
        raise BookingError("a booking must end after it starts")
    if start.date() != end.date():
        raise BookingError("a booking must start and end on the same day")
    day_start = start.replace(hour=WORKDAY_START, minute=0, second=0, microsecond=0)
    day_end = start.replace(hour=WORKDAY_END, minute=0, second=0, microsecond=0)
    if start < day_start or end > day_end:
        raise BookingError(f"bookings must be between {WORKDAY_START}:00 and {WORKDAY_END}:00")
    if end - start < MIN_BOOKING:
        raise BookingError("bookings are at least 15 minutes")
    if end - start > MAX_BOOKING:
        raise BookingError("bookings are at most 4 hours")


class Calendar:
    """All rooms and their bookings."""

    def __init__(self, rooms):
        self.rooms = {room.name: room for room in rooms}
        self.bookings = {room.name: [] for room in rooms}

    def book(self, room, start, end, organizer, title=""):
        """Book a room. Returns the Booking, or raises BookingError."""
        if room not in self.rooms:
            raise BookingError(f"no room called {room!r}")
        check_hours(start, end)
        booking = Booking(room, start, end, organizer, title)
        for existing in self.bookings[room]:
            if overlaps(existing, booking):
                raise BookingError(
                    f"{room} is booked from {existing.start:%H:%M} to {existing.end:%H:%M} by {existing.organizer}"
                )
        self.bookings[room].append(booking)
        self.bookings[room].sort(key=lambda b: b.start)
        return booking

    def cancel(self, booking):
        """Remove a booking. Raises BookingError if it isn't in the calendar."""
        try:
            self.bookings[booking.room].remove(booking)
        except (KeyError, ValueError):
            raise BookingError("that booking isn't in the calendar") from None

    def bookings_on(self, room, day):
        """A room's bookings on one day, earliest first."""
        return [b for b in self.bookings[room] if b.start.date() == day]

    def free_slots(self, room, day, minimum=MIN_BOOKING):
        """Free [start, end) gaps of at least `minimum` in a room's working day."""
        cursor = datetime(day.year, day.month, day.day, WORKDAY_START)
        day_end = datetime(day.year, day.month, day.day, WORKDAY_END)
        slots = []
        for booking in self.bookings_on(room, day):
            if booking.start - cursor >= minimum:
                slots.append((cursor, booking.start))
            cursor = max(cursor, booking.end)
        if day_end - cursor >= minimum:
            slots.append((cursor, day_end))
        return slots

    def find_room(self, start, end, seats=1, video=False):
        """Names of rooms that are free for [start, end) and fit the request."""
        check_hours(start, end)
        wanted = Booking("", start, end, "")
        found = []
        for name, room in sorted(self.rooms.items()):
            if room.seats < seats or (video and not room.has_video):
                continue
            if any(overlaps(existing, wanted) for existing in self.bookings[name]):
                continue
            found.append(name)
        return found

    def utilization(self, day):
        """Share of each room's working day that is booked, from 0 to 1."""
        working = timedelta(hours=WORKDAY_END - WORKDAY_START)
        report = {}
        for name in sorted(self.rooms):
            booked = sum((b.duration for b in self.bookings_on(name, day)), timedelta())
            report[name] = round(booked / working, 3)
        return report

    def book_weekly(self, room, start, end, organizer, weeks, title=""):
        """Book the same slot every week for `weeks` weeks, all or nothing."""
        made = []
        try:
            for week in range(weeks):
                shift = timedelta(weeks=week)
                made.append(self.book(room, start + shift, end + shift, organizer, title))
        except BookingError:
            for booking in made:
                self.cancel(booking)
            raise
        return made
''',
        "tests": '''
from datetime import date, datetime
def at(hour, minute=0):
    return datetime(2026, 12, 1, hour, minute)
first = Booking("Oak", at(9), at(10), "ana")
assert not overlaps(first, Booking("Oak", at(10), at(11), "ben"))
assert not overlaps(Booking("Oak", at(8), at(9), "cy"), first)
assert overlaps(first, Booking("Oak", at(9, 30), at(10, 30), "ben"))
assert overlaps(first, Booking("Oak", at(9), at(10), "ben"))
assert overlaps(first, Booking("Oak", at(8), at(12), "ben"))
calendar = Calendar([Room("Oak", 6)])
calendar.book("Oak", at(9), at(10), "ana")
calendar.book("Oak", at(10), at(11), "ben")
assert calendar.free_slots("Oak", date(2026, 12, 1))[0] == (at(8), at(9))
''',
    },
]


def js_cart_module():
    """A long JavaScript checkout module and the object computeTotal(SAMPLE_CART) returns.

    The expected values are computed here with the same rules, in integer cents.
    """
    cart = [
        ("NB-01", "Dotted notebook", 1299, 3, "stationery"),
        ("PEN-12", "Gel pen 12-pack", 899, 1, "stationery"),
        ("TEA-03", "Loose-leaf tea", 1450, 4, "food"),
        ("LAMP-2", "Desk lamp", 3999, 1, "clearance"),
        ("MUG-07", "Travel mug", 2199, 2, "kitchen"),
    ]
    lines = []
    for sku, name, price, qty, category in cart:
        base = price * qty
        # 3 or more of one item: 10% off that line, except clearance items
        discount = round(base * 0.10) if qty >= 3 and category != "clearance" else 0
        lines.append((base - discount, category))
    subtotal = sum(amount for amount, _ in lines)
    coupon = 500 if subtotal >= 5000 else 0
    taxable = sum(amount for amount, category in lines if category != "food")
    # the coupon comes off the taxable part first
    taxable = max(0, taxable - coupon)
    tax = round(taxable * 0.13)
    shipping = 0 if subtotal - coupon >= 7500 else 999
    expected = {
        "subtotalCents": subtotal,
        "couponCents": coupon,
        "taxCents": tax,
        "shippingCents": shipping,
        "totalCents": subtotal - coupon + tax + shipping,
    }

    items = "\n".join(
        f"  {{ sku: '{sku}', name: '{name}', priceCents: {price}, quantity: {qty}, category: '{category}' }},"
        for sku, name, price, qty, category in cart
    )
    module = f"""/**
 * checkout.js
 *
 * Computes the totals shown on the checkout page and on the emailed receipt.
 * The receipt service and the web checkout both import computeTotal() from
 * here, so the two can never disagree about what a customer was charged.
 *
 * All amounts are integers in cents. Never introduce floats for money here:
 * percentages are applied with Math.round() once per line, never per unit.
 */

'use strict';

// ---------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------

/** Sales tax rate (Ontario HST). Food is exempt, see isTaxable(). */
const TAX_RATE = 0.13;

/** Buying this many of one item gets the multi-buy discount on that line. */
const MULTI_BUY_MIN_QUANTITY = 3;

/** The multi-buy discount rate. */
const MULTI_BUY_RATE = 0.10;

/** Categories that never get promotions (they're already marked down). */
const NO_PROMO_CATEGORIES = new Set(['clearance']);

/** Categories exempt from sales tax. */
const TAX_EXEMPT_CATEGORIES = new Set(['food']);

/** The automatic coupon: this much off once the subtotal reaches the minimum. */
const AUTO_COUPON = {{
  amountCents: 500,
  minimumSubtotalCents: 5000,
}};

/** Free shipping once the subtotal after coupons reaches this; else a flat rate. */
const FREE_SHIPPING_MINIMUM_CENTS = 7500;
const FLAT_SHIPPING_CENTS = 999;

// ---------------------------------------------------------------------------
// The cart the receipt preview renders in the style guide
// ---------------------------------------------------------------------------

const SAMPLE_CART = [
{items}
];

// ---------------------------------------------------------------------------
// Line helpers
// ---------------------------------------------------------------------------

/**
 * Whether a line's category allows promotions.
 * @param {{{{category: string}}}} item
 * @returns {{boolean}}
 */
function promoAllowed(item) {{
  return !NO_PROMO_CATEGORIES.has(item.category);
}}

/**
 * Whether a line is subject to sales tax.
 * @param {{{{category: string}}}} item
 * @returns {{boolean}}
 */
function isTaxable(item) {{
  return !TAX_EXEMPT_CATEGORIES.has(item.category);
}}

/**
 * The multi-buy discount for one line, in cents (0 if it doesn't apply).
 * Applied to the whole line once, rounded once.
 * @param {{{{priceCents: number, quantity: number, category: string}}}} item
 * @returns {{number}}
 */
function multiBuyDiscount(item) {{
  if (item.quantity < MULTI_BUY_MIN_QUANTITY) {{
    return 0;
  }}
  if (!promoAllowed(item)) {{
    return 0;
  }}
  return Math.round(item.priceCents * item.quantity * MULTI_BUY_RATE);
}}

/**
 * A line's amount after its own discounts, in cents.
 * @param {{object}} item
 * @returns {{{{amountCents: number, taxable: boolean}}}}
 */
function priceLine(item) {{
  const base = item.priceCents * item.quantity;
  return {{
    amountCents: base - multiBuyDiscount(item),
    taxable: isTaxable(item),
  }};
}}

// ---------------------------------------------------------------------------
// Cart totals
// ---------------------------------------------------------------------------

/**
 * The automatic coupon for a subtotal, in cents.
 * @param {{number}} subtotalCents
 * @returns {{number}}
 */
function couponFor(subtotalCents) {{
  if (subtotalCents >= AUTO_COUPON.minimumSubtotalCents) {{
    return AUTO_COUPON.amountCents;
  }}
  return 0;
}}

/**
 * Sales tax in cents. The coupon is taken off the taxable amount first
 * (never below zero), then the rate is applied once and rounded.
 * @param {{number}} taxableCents
 * @param {{number}} couponCents
 * @returns {{number}}
 */
function taxFor(taxableCents, couponCents) {{
  const base = Math.max(0, taxableCents - couponCents);
  return Math.round(base * TAX_RATE);
}}

/**
 * Shipping in cents for the subtotal after coupons.
 * @param {{number}} afterCouponCents
 * @returns {{number}}
 */
function shippingFor(afterCouponCents) {{
  return afterCouponCents >= FREE_SHIPPING_MINIMUM_CENTS ? 0 : FLAT_SHIPPING_CENTS;
}}

/**
 * Everything the checkout page shows, in cents.
 * @param {{Array<object>}} cart
 * @returns {{{{subtotalCents: number, couponCents: number, taxCents: number,
 *            shippingCents: number, totalCents: number}}}}
 */
function computeTotal(cart) {{
  let subtotalCents = 0;
  let taxableCents = 0;
  for (const item of cart) {{
    const line = priceLine(item);
    subtotalCents += line.amountCents;
    if (line.taxable) {{
      taxableCents += line.amountCents;
    }}
  }}
  const couponCents = couponFor(subtotalCents);
  const taxCents = taxFor(taxableCents, couponCents);
  const shippingCents = shippingFor(subtotalCents - couponCents);
  return {{
    subtotalCents,
    couponCents,
    taxCents,
    shippingCents,
    totalCents: subtotalCents - couponCents + taxCents + shippingCents,
  }};
}}

module.exports = {{ computeTotal, SAMPLE_CART }};
"""
    return module, expected
