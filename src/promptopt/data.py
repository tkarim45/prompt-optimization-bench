"""A support-ticket routing task with an *org-specific* labeling convention.

Prompt optimization only shows a real, attributable lift when the task has a rule the model can't
guess from general knowledge but *can* learn from examples or a good instruction. So this is ticket
routing to five internal teams, where several routing rules are organization-specific and cut against
the obvious surface reading:

- login / password / 2FA / suspicious-activity tickets go to **Security**, not Infra or Success —
  even the ones that mention a deploy or an outage.
- anything about dashboards, reports, or data exports goes to **DataPlatform**, even when the
  complaint is about *speed* (which sounds like Infra) or *invoices* (which sounds like Billing).
- money — invoices, charges, refunds, plans — goes to **Billing**.
- outages, latency, servers, and deployments (that aren't about login or dashboards) go to **Infra**.
- onboarding, how-to, training, and feature requests go to **Success**.

A zero-shot model applies generic intuition and misroutes the boundary cases; few-shot demonstrations
or an instruction that states the conventions can teach them. Gold labels are objective — defined by
the conventions above — so the accuracy lift measures the *prompt*, not label noise.
"""
from __future__ import annotations

from dataclasses import dataclass

TEAMS = ("Security", "Billing", "DataPlatform", "Infra", "Success")


@dataclass(frozen=True)
class Ticket:
    id: str
    text: str
    team: str          # gold routing label


# Split is fixed (first N = dev/train pool, rest = test) so runs are reproducible.
TICKETS: tuple[Ticket, ...] = (
    # --- clear cases (both zero-shot and optimized should get these) ---
    Ticket("t01", "I was double-charged on my last invoice, can I get a refund?", "Billing"),
    Ticket("t02", "The whole site is down and returning 500 errors for everyone.", "Infra"),
    Ticket("t03", "How do I invite a new teammate to my workspace?", "Success"),
    Ticket("t04", "I can't reset my password, the email never arrives.", "Security"),
    Ticket("t05", "The weekly revenue dashboard won't load any charts.", "DataPlatform"),
    Ticket("t06", "Can you walk me through setting up my first project?", "Success"),
    Ticket("t07", "My credit card was declined but I was still charged.", "Billing"),
    Ticket("t08", "We're seeing 30-second API latency across all endpoints.", "Infra"),
    Ticket("t09", "Someone logged into my account from a country I've never visited.", "Security"),
    Ticket("t10", "I need to export the sales report to CSV for my board deck.", "DataPlatform"),
    Ticket("t11", "What's the difference between the Pro and Enterprise plans?", "Billing"),
    Ticket("t12", "Please enable two-factor authentication on my account.", "Security"),
    Ticket("t13", "Our nightly ETL job failed and the tables are stale.", "DataPlatform"),
    Ticket("t14", "The deploy last night took the payments service offline.", "Infra"),
    Ticket("t15", "Is there a tutorial for building custom workflows?", "Success"),
    # --- convention-dependent boundary cases (where the prompt earns its keep) ---
    Ticket("t16", "The analytics dashboard is really slow to render this week.", "DataPlatform"),
    Ticket("t17", "I can't log in right after you pushed the new release.", "Security"),
    Ticket("t18", "How do I export all my past invoices for accounting?", "Billing"),
    Ticket("t19", "My 2FA code stopped working after the maintenance window.", "Security"),
    Ticket("t20", "The reports export button throws an error every time.", "DataPlatform"),
    Ticket("t21", "Login page keeps timing out even though the status page is green.", "Security"),
    Ticket("t22", "The dashboard numbers look wrong after the server migration.", "DataPlatform"),
    Ticket("t23", "I got locked out after too many failed login attempts.", "Security"),
    Ticket("t24", "Can I get a data dump of all my account's events?", "DataPlatform"),
    Ticket("t25", "Suspicious password-reset emails I never requested keep coming.", "Security"),
    Ticket("t26", "The billing dashboard shows the wrong total for this month.", "DataPlatform"),
    Ticket("t27", "There's an unrecognized charge from your company on my statement.", "Billing"),
    Ticket("t28", "The whole cluster is throwing out-of-memory errors under load.", "Infra"),
    Ticket("t29", "I'd love a feature to schedule reports to email automatically.", "Success"),
    Ticket("t30", "My account got suspended for suspicious activity, please review.", "Security"),
    Ticket("t31", "The CDN seems to be serving stale assets after the release.", "Infra"),
    Ticket("t32", "How can I downgrade my subscription to the cheaper tier?", "Billing"),
    Ticket("t33", "The data pipeline is dropping about 5% of events silently.", "DataPlatform"),
    Ticket("t34", "New user here — where do I even start with the product?", "Success"),
    Ticket("t35", "My SSO login redirects in a loop and never signs me in.", "Security"),
    Ticket("t36", "Latency on the checkout endpoint spiked to 10 seconds.", "Infra"),
    Ticket("t37", "Please refund the annual plan, I upgraded by mistake.", "Billing"),
    Ticket("t38", "The metrics dashboard is missing all of yesterday's data.", "DataPlatform"),
    Ticket("t39", "Can someone train my team on the new admin console?", "Success"),
    Ticket("t40", "I keep getting logged out every few minutes since the update.", "Security"),
    Ticket("t41", "Our staging servers are unreachable after the config change.", "Infra"),
    Ticket("t42", "Where do I find and download my monthly receipts?", "Billing"),
    Ticket("t43", "The scheduled report didn't generate this morning.", "DataPlatform"),
    Ticket("t44", "How do I set up notifications for my project?", "Success"),
    Ticket("t45", "A former employee can still log in — revoke their access.", "Security"),
    Ticket("t46", "The API gateway is returning 502s intermittently.", "Infra"),
    Ticket("t47", "I want to add three more seats to my current plan.", "Billing"),
    Ticket("t48", "The customer-churn dashboard hasn't refreshed in two days.", "DataPlatform"),
)


def split(n_dev: int = 15) -> tuple[list[Ticket], list[Ticket]]:
    """Return (dev_pool, test). The dev pool is the demo/eval budget prompt optimization is allowed to
    use; test is held out and scores every strategy."""
    return list(TICKETS[:n_dev]), list(TICKETS[n_dev:])
