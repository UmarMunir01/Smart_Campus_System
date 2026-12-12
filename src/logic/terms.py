"""First-Order Logic terms, predicates, Horn rules, and unification.

Provides representation for logical constants, variables (prefixed with '?'),
predicate expressions, and standard recursive syntactic unification.
"""

from typing import Any, Dict, List, Optional, Tuple, Union


def is_variable(term: Any) -> bool:
    """Check if a term represents a first-order logic variable.

    Convention: variables are strings starting with '?' (e.g. '?x', '?c', '?l').

    Args:
        term: String or term representation.

    Returns:
        True if the term is a variable, False otherwise.
    """
    return isinstance(term, str) and term.startswith("?")


def is_constant(term: Any) -> bool:
    """Check if a term represents a first-order logic ground constant.

    Args:
        term: Term to inspect.

    Returns:
        True if the term is non-variable string or literal, False otherwise.
    """
    return isinstance(term, str) and not term.startswith("?")


class Predicate:
    """Represents a first-order logic atomic formula P(t1, t2, ..., tn)."""

    def __init__(self, name: str, args: Union[List[str], Tuple[str, ...]]) -> None:
        """Initialize atomic predicate.

        Args:
            name: Symbol name of the predicate (e.g. 'Teaches', 'Eligible').
            args: Tuple or list of argument terms (constants or variables).

        Returns:
            None.
        """
        self.name = str(name).strip()
        self.args = tuple(str(a).strip() for a in args)

    @property
    def arity(self) -> int:
        """Return the number of arguments (arity) of this predicate.

        Args:
            None.

        Returns:
            Integer arity count.
        """
        return len(self.args)

    def is_ground(self) -> bool:
        """Check if all arguments of the predicate are ground constants.

        Args:
            None.

        Returns:
            True if no variable arguments exist, False otherwise.
        """
        return all(is_constant(arg) for arg in self.args)

    def substitute(self, theta: Dict[str, str]) -> "Predicate":
        """Apply a variable binding substitution mapping to this predicate.

        Args:
            theta: Dictionary mapping variable names (e.g. '?x') to terms.

        Returns:
            New Predicate instance with bound variables replaced.
        """
        new_args = [theta.get(arg, arg) for arg in self.args]
        return Predicate(self.name, new_args)

    def __repr__(self) -> str:
        """Return canonical string representation P(t1, t2, ...).

        Args:
            None.

        Returns:
            Human-readable predicate string.
        """
        args_str = ", ".join(self.args)
        return f"{self.name}({args_str})"

    def __eq__(self, other: Any) -> bool:
        """Equality comparison between two predicates.

        Args:
            other: Other object to compare against.

        Returns:
            True if names and argument tuples match exactly.
        """
        if not isinstance(other, Predicate):
            return False
        return self.name == other.name and self.args == other.args

    def __hash__(self) -> int:
        """Compute hash for predicate storage in sets or dictionaries.

        Args:
            None.

        Returns:
            Integer hash value.
        """
        return hash((self.name, self.args))


class Rule:
    """Represents a definite Horn clause rule: Body1 AND Body2 AND ... => Head."""

    def __init__(
        self,
        rule_id: str,
        head: Predicate,
        body: List[Predicate],
        source: str = "[PDF-DIAGRAM]",
        description: str = "",
    ) -> None:
        """Initialize a definite Horn rule.

        Args:
            rule_id: Unique rule identifier (e.g. 'R1', 'R2', 'B1').
            head: Consequent atomic predicate derived when the body is satisfied.
            body: List of antecedent atomic premises required to trigger the rule.
            source: Evidence tier tag (e.g. '[PDF-DIAGRAM]' or '[DESIGN EXTENSION]').
            description: Human-readable textual representation of the rule.

        Returns:
            None.
        """
        self.rule_id = rule_id
        self.head = head
        self.body = list(body)
        self.source = source
        self.description = description or (
            f"{' AND '.join(repr(b) for b in self.body)} => {repr(self.head)}"
        )

    def __repr__(self) -> str:
        """Return formatted string representation of the rule.

        Args:
            None.

        Returns:
            Readable rule description string.
        """
        return f"Rule[{self.rule_id}]: {self.description}"


def unify_var(var: str, x: Any, theta: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
    """Unify a variable with a term in the context of an existing substitution.

    Args:
        var: Variable name string starting with '?'.
        x: Term to bind to the variable.
        theta: Current substitution dictionary or None if unviable.

    Returns:
        Updated substitution dictionary, or None if unification fails.
    """
    if theta is None:
        return None
    if var in theta:
        return unify(theta[var], x, theta)
    if is_variable(x) and x in theta:
        return unify(var, theta[x], theta)
    new_theta = dict(theta)
    new_theta[var] = str(x)
    return new_theta


def unify(
    x: Any, y: Any, theta: Optional[Dict[str, str]] = None
) -> Optional[Dict[str, str]]:
    """Syntactic unification algorithm finding the Most General Unifier (MGU).

    Args:
        x: First term, predicate, or list of terms.
        y: Second term, predicate, or list of terms.
        theta: Existing substitution mapping (default empty dict).

    Returns:
        Most General Unifier substitution dictionary, or None if terms cannot unify.
    """
    if theta is None:
        theta = {}

    if x == y:
        return theta
    if is_variable(x):
        return unify_var(x, y, theta)
    if is_variable(y):
        return unify_var(y, x, theta)

    if isinstance(x, Predicate) and isinstance(y, Predicate):
        if x.name != y.name or x.arity != y.arity:
            return None
        return unify(x.args, y.args, theta)

    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        if len(x) != len(y):
            return None
        curr_theta = theta
        for xi, yi in zip(x, y):
            curr_theta = unify(xi, yi, curr_theta)
            if curr_theta is None:
                return None
        return curr_theta

    return None
