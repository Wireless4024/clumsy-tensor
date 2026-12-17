//! Read selector projections, not expanded Rust or target-specific export sets.
use super::POINTWISE;
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use proc_macro2::{
    Delimiter,
    TokenStream,
    TokenTree,
};
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fs,
    path::Path,
};

type Tokens = Vec<TokenTree>;

#[derive(Default, Debug)]
pub(super) struct Coverage {
    pub(super) kernels: BTreeSet<String>,
    pub(super) dtypes: BTreeSet<String>,
}

impl Coverage {
    fn add(&mut self, selector: &str, decimals: &BTreeSet<String>) -> Result<()> {
        let (operation, dtype) = selector
            .strip_prefix("clumsy_")
            .and_then(|name| name.rsplit_once('_'))
            .context("selection requires clumsy_operation_dtype")?;
        ensure!(
            !operation.is_empty() && !dtype.is_empty(),
            "empty operation or dtype in {selector}"
        );
        self.kernels.insert(format!("kernel-{}", operation.replace('_', "-")));
        if !decimals.contains(dtype) {
            self.dtypes.insert(format!("dtype-{dtype}"));
        }
        Ok(())
    }
}

struct Call {
    owner: Option<String>,
    name: String,
    variable: bool,
    args: Tokens,
}

struct Selection {
    owner: Option<String>,
    value: Tokens,
}

/// The parameters one `macro_rules!` rule accepts.
struct Matcher {
    owner: Box<str>,
    parameters: Box<[TokenTree]>,
}

struct Source {
    path: String,
    calls: Vec<Call>,
    selections: Vec<Selection>,
    matchers: Vec<Matcher>,
}

fn ident(token: &TokenTree, name: &str) -> bool {
    matches!(token, TokenTree::Ident(value) if value == name)
}

fn punct(token: &TokenTree, value: char) -> bool {
    matches!(token, TokenTree::Punct(p) if p.as_char() == value)
}

fn name(tokens: &[TokenTree]) -> Result<String> {
    if let [TokenTree::Ident(value)] = tokens {
        Ok(value.to_string())
    } else {
        bail!("expected an identifier, found {}", display(tokens))
    }
}

fn display(tokens: &[TokenTree]) -> String {
    tokens.iter().cloned().collect::<TokenStream>().to_string()
}

fn group(token: &TokenTree, delimiter: Delimiter) -> Result<Tokens> {
    match token {
        TokenTree::Group(g) if g.delimiter() == delimiter => Ok(g.stream().into_iter().collect()),
        _ => bail!("expected a {delimiter:?} group, found {token}"),
    }
}

// Groups are already balanced by proc_macro2. Angle depth is only needed for
// commas in table type arguments; arrows do not close an angle group.
fn split(tokens: &[TokenTree], separator: char) -> Vec<&[TokenTree]> {
    let mut fields = Vec::new();
    let mut start = 0;
    let mut angle = 0usize;
    for (index, token) in tokens.iter().enumerate() {
        if separator == ',' {
            if punct(token, '<') {
                angle += 1;
            } else if punct(token, '>')
                && !index
                    .checked_sub(1)
                    .is_some_and(|i| punct(&tokens[i], '=') || punct(&tokens[i], '-'))
            {
                angle = angle.saturating_sub(1);
            }
        }
        if angle == 0 && punct(token, separator) {
            fields.push(&tokens[start..index]);
            start = index + 1;
        }
    }
    if start < tokens.len() {
        fields.push(&tokens[start..]);
    }
    fields
}

impl Source {
    fn parse(path: &str, text: &str) -> Result<Self> {
        let tokens = text
            .parse::<TokenStream>()
            .map_err(|e| anyhow::anyhow!("{path}: cannot tokenize source: {e}"))?;
        let mut source = Self {
            path: path.into(),
            calls: Vec::new(),
            selections: Vec::new(),
            matchers: Vec::new(),
        };
        source.walk(tokens.into_iter().collect(), None)?;
        Ok(source)
    }

    fn walk(&mut self, tokens: Tokens, owner: Option<&str>) -> Result<()> {
        let mut index = 0;
        while index < tokens.len() {
            if index + 3 < tokens.len() && ident(&tokens[index], "macro_rules") && punct(&tokens[index + 1], '!') {
                let owner = name(&tokens[index + 2..index + 3])?;
                let rules = group(&tokens[index + 3], Delimiter::Brace)?;
                // A rule reads `matcher => transcriber`, so only a matcher is followed by an arrow.
                for (position, rule) in rules.iter().enumerate() {
                    if let TokenTree::Group(matcher) = rule
                        && rules.get(position + 1).is_some_and(|t| punct(t, '='))
                        && rules.get(position + 2).is_some_and(|t| punct(t, '>'))
                    {
                        self.matchers.push(Matcher {
                            owner: owner.as_str().into(),
                            parameters: matcher.stream().into_iter().collect(),
                        });
                    }
                }
                self.walk(rules, Some(&owner))?;
                index += 4;
                continue;
            }
            if punct(&tokens[index], '#')
                && let Some(TokenTree::Group(attribute)) = tokens.get(index + 1)
            {
                let attribute: Tokens = attribute.stream().into_iter().collect();
                if let [.., TokenTree::Ident(kernel), TokenTree::Group(arguments)] = attribute.as_slice()
                    && kernel == "kernel"
                    && arguments.delimiter() == Delimiter::Parenthesis
                {
                    let args: Tokens = arguments.stream().into_iter().collect();
                    for field in split(&args, ',') {
                        if field.first().is_some_and(|t| ident(t, "selection")) {
                            ensure!(
                                field.len() >= 3 && punct(&field[1], '='),
                                "{}: malformed selection in {}",
                                self.path,
                                display(field)
                            );
                            self.selections.push(Selection {
                                owner: owner.map(str::to_owned),
                                value: field[2..].to_vec(),
                            });
                        }
                    }
                }
                index += 2;
                continue;
            }
            if let TokenTree::Ident(callee) = &tokens[index]
                && tokens.get(index + 1).is_some_and(|t| punct(t, '!'))
                && let Some(TokenTree::Group(arguments)) = tokens.get(index + 2)
            {
                let args: Tokens = arguments.stream().into_iter().collect();
                self.calls.push(Call {
                    owner: owner.map(str::to_owned),
                    name: callee.to_string(),
                    variable: index > 0 && punct(&tokens[index - 1], '$'),
                    args: args.clone(),
                });
                self.walk(args, owner)?;
                index += 3;
                continue;
            }
            if let TokenTree::Group(g) = &tokens[index] {
                self.walk(g.stream().into_iter().collect(), owner)?;
            }
            index += 1;
        }
        Ok(())
    }

    fn calls(&self, callee: &str, owner: Option<&str>) -> Vec<&Call> {
        self.calls
            .iter()
            .filter(|call| call.name == callee && call.owner.as_deref() == owner)
            .collect()
    }

    fn templates(&self, owner: &str, variables: &[&str], used: &mut BTreeSet<usize>) -> Result<Vec<Expression>> {
        let mut templates = Vec::new();
        for (index, selection) in self
            .selections
            .iter()
            .enumerate()
            .filter(|(_, s)| s.owner.as_deref() == Some(owner))
        {
            let expression = Expression::parse(&selection.value)?;
            ensure!(
                expression.variables() == variables.iter().map(|v| (*v).to_owned()).collect(),
                "unsupported {owner}! selection binding: {} (expected {})",
                display(&selection.value),
                variables.join(", ")
            );
            used.insert(index);
            templates.push(expression);
        }
        ensure!(!templates.is_empty(), "{owner}! has no selection attributes");
        Ok(templates)
    }

    fn variable(&self, owner: &str, variable: &str, used: &mut BTreeSet<usize>) -> Result<()> {
        for template in self.templates(owner, &[variable], used)? {
            ensure!(
                matches!(template, Expression::Variable(ref name) if name == variable),
                "{owner}!: expected selection variable {variable}"
            );
        }
        Ok(())
    }
}

#[derive(Debug)]
enum Part {
    Literal(String),
    Variable(String, bool),
}

#[derive(Debug)]
enum Expression {
    Literal(String),
    Variable(String),
    Paste(Vec<Part>),
}

impl Expression {
    fn parse(tokens: &[TokenTree]) -> Result<Self> {
        if let [TokenTree::Ident(value)] = tokens {
            return Ok(Self::Literal(value.to_string()));
        }
        if tokens.len() == 2 && punct(&tokens[0], '$') {
            return Ok(Self::Variable(name(&tokens[1..])?));
        }
        if let [TokenTree::Group(g)] = tokens
            && g.delimiter() == Delimiter::Bracket
        {
            let inner: Tokens = g.stream().into_iter().collect();
            ensure!(
                inner.len() >= 3 && punct(&inner[0], '<') && punct(inner.last().unwrap(), '>'),
                "unsupported selection paste: {}",
                display(tokens)
            );
            let mut parts = Vec::new();
            let mut index = 1;
            while index < inner.len() - 1 {
                if punct(&inner[index], '$') {
                    let variable = name(inner.get(index + 1..index + 2).context("missing paste variable")?)?;
                    index += 2;
                    let snake = inner.get(index).is_some_and(|t| punct(t, ':'));
                    if snake {
                        ensure!(
                            inner.get(index + 1).is_some_and(|t| ident(t, "snake")),
                            "only :snake selection pastes are supported"
                        );
                        index += 2;
                    }
                    parts.push(Part::Variable(variable, snake));
                } else {
                    parts.push(Part::Literal(name(&inner[index..index + 1])?));
                    index += 1;
                }
            }
            return Ok(Self::Paste(parts));
        }
        bail!("unsupported selection schema: {}", display(tokens))
    }

    fn variables(&self) -> BTreeSet<String> {
        match self {
            Self::Literal(_) => BTreeSet::new(),
            Self::Variable(name) => [name.clone()].into(),
            Self::Paste(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    Part::Variable(name, _) => Some(name.clone()),
                    Part::Literal(_) => None,
                })
                .collect(),
        }
    }

    fn resolve(&self, bindings: &[(&str, &str)]) -> Result<String> {
        let lookup = |name: &str| {
            bindings
                .iter()
                .find_map(|(key, value)| (*key == name).then_some(*value))
                .with_context(|| format!("unbound selection variable {name}"))
        };
        match self {
            Self::Literal(value) => Ok(value.clone()),
            Self::Variable(name) => Ok(lookup(name)?.into()),
            Self::Paste(parts) => {
                let mut result = String::new();
                for part in parts {
                    match part {
                        Part::Literal(text) => result.push_str(text),
                        Part::Variable(name, convert) => {
                            let value = lookup(name)?;
                            result.push_str(&if *convert { snake(value) } else { value.into() });
                        }
                    }
                }
                Ok(result)
            }
        }
    }
}

fn snake(value: &str) -> String {
    let chars: Vec<_> = value.chars().collect();
    let mut result = String::new();
    for (index, &ch) in chars.iter().enumerate() {
        if ch.is_uppercase()
            && index > 0
            && (chars[index - 1].is_lowercase()
                || (chars[index - 1].is_uppercase() && chars.get(index + 1).is_some_and(|c| c.is_lowercase())))
        {
            result.push('_');
        }
        result.extend(ch.to_lowercase());
    }
    result
}

fn selected_argument(args: &[TokenTree]) -> Result<&[TokenTree]> {
    let args = split(args, ',');
    match args.len() {
        6 => Ok(args[4]),
        8 => Ok(args[6]),
        count => bail!("entry! expects 6 or 8 fields, found {count}"),
    }
}

fn forwarding(source: &Source, owner: &str, callee: &str, index: usize, variable: &str) -> Result<()> {
    let calls = source.calls(callee, Some(owner));
    ensure!(!calls.is_empty(), "{owner}! no longer forwards to {callee}!");
    for call in calls {
        let fields = split(&call.args, ',');
        let argument = fields.get(index).context("missing selector forwarding argument")?;
        ensure!(
            matches!(Expression::parse(argument)?, Expression::Variable(ref name) if name == variable),
            "{owner}! -> {callee}!: unsupported selector binding {}",
            display(argument)
        );
    }
    Ok(())
}

/// The rows of a file-local `entries!` table whose kernels bind
/// `selection=$selection`. The table's one rule declares `$selection:ident`
/// among its comma-separated parameters, and each row names its selection as a
/// literal entry in that position.
fn selection_rows(
    source: &Source,
    coverage: &mut Coverage,
    decimals: &BTreeSet<String>,
    used: &mut BTreeSet<usize>,
) -> Result<()> {
    source.variable("entries", "selection", used)?;
    let mut matchers = source.matchers.iter().filter(|matcher| &*matcher.owner == "entries");
    let (Some(matcher), None) = (matchers.next(), matchers.next()) else {
        bail!("entries! requires exactly one rule")
    };
    let position = split(&matcher.parameters, ',')
        .iter()
        .position(|parameter| {
            matches!(parameter, [dollar, variable, colon, fragment]
                if punct(dollar, '$') && ident(variable, "selection") && punct(colon, ':') && ident(fragment, "ident"))
        })
        .context("entries! declares no $selection:ident parameter")?;
    let rows = source.calls("entries", None);
    ensure!(!rows.is_empty(), "entries! has no rows");
    for row in rows {
        let fields = split(&row.args, ',');
        let selection = fields
            .get(position)
            .with_context(|| format!("entries! row has no selection: {}", display(&row.args)))?;
        coverage.add(&Expression::parse(selection)?.resolve(&[])?, decimals)?;
    }
    Ok(())
}

// Read tag : type or tag => type. Types stay opaque; only table delimiters and
// the selector-bearing tags are relevant to this check.
fn tags(tokens: &[TokenTree], arrow: bool) -> Result<Vec<String>> {
    let mut result = Vec::new();
    for row in split(tokens, ',') {
        let offset = if arrow { 3 } else { 2 };
        ensure!(
            row.len() > offset
                && if arrow {
                    punct(&row[1], '=') && punct(&row[2], '>')
                } else {
                    punct(&row[1], ':')
                },
            "expected tag {} type, found {}",
            if arrow { "=>" } else { ":" },
            display(row)
        );
        result.push(name(&row[..1])?);
    }
    ensure!(!result.is_empty(), "empty dtype or mask table");
    Ok(result)
}

fn unary(
    source: &Source,
    coverage: &mut Coverage,
    decimals: &BTreeSet<String>,
    used: &mut BTreeSet<usize>,
) -> Result<()> {
    source.variable("unary_table", "name", used)?;
    forwarding(source, "unary_table", "backward_entries", 4, "name")?;
    forwarding(source, "unary_table", "grouped_entry", 3, "name")?;
    let dispatch = source.calls("unary_table", Some("unary_table"));
    ensure!(!dispatch.is_empty(), "unary_table! has no internal selector forwarding");
    for call in dispatch {
        let fields = split(&call.args, ',');
        ensure!(
            fields
                .first()
                .is_some_and(|field| display(field).replace(' ', "") == "@entry$name"),
            "unary_table!: unsupported internal selector binding"
        );
    }
    let calls: Vec<_> = source
        .calls
        .iter()
        .filter(|c| c.name == "unary_table" && c.owner.as_deref() != Some("unary_table"))
        .collect();
    ensure!(!calls.is_empty(), "unary_table! has no rows");
    for call in calls {
        let fields = split(&call.args, ';');
        ensure!(
            !fields.is_empty() && fields.len().is_multiple_of(2),
            "unary_table! expects declaration; roles; rows"
        );
        for row in fields.as_chunks::<2>().0 {
            let declaration = row[0];
            ensure!(
                declaration.len() >= 5 && punct(&declaration[1], ':') && punct(&declaration[3], ','),
                "malformed unary_table! declaration: {}",
                display(declaration)
            );
            let triple = group(&declaration[2], Delimiter::Parenthesis)?;
            ensure!(
                split(&triple, ',').len() == 3,
                "unary_table! expects (operation, storage, parameter)"
            );
            let construction = split(&declaration[4..], ',');
            ensure!(
                construction.len() == 2
                    && construction
                        .iter()
                        .all(|part| part.windows(2).any(|pair| punct(&pair[0], '=') && punct(&pair[1], '>'))),
                "unary_table! expects constructor and capture bindings"
            );
            ensure!(
                split(row[1], ',').len() == 3,
                "unary_table! expects scalar, grouped and backward roles"
            );
            coverage.add(&name(&declaration[..1])?, decimals)?;
        }
    }
    Ok(())
}

fn table_templates(source: &Source, owner: &str, variables: &[&str]) -> Result<Vec<Expression>> {
    let calls = source.calls("entry", Some(owner));
    ensure!(!calls.is_empty(), "{owner}! has no entry! selectors");
    calls
        .into_iter()
        .map(|call| {
            let expression = Expression::parse(selected_argument(&call.args)?)?;
            ensure!(
                expression.variables() == variables.iter().map(|v| (*v).into()).collect(),
                "{owner}!: unsupported entry! selection binding"
            );
            Ok(expression)
        })
        .collect()
}

fn binary(
    source: &Source,
    coverage: &mut Coverage,
    decimals: &BTreeSet<String>,
    used: &mut BTreeSet<usize>,
) -> Result<()> {
    source.variable("entry", "selector", used)?;
    source.variable("packet_entry", "name", used)?;
    forwarding(source, "entry", "entry", 6, "name")?;
    forwarding(source, "entry", "packet_entry", 4, "name")?;
    for (producer, variables) in [
        ("binary_exports", &["op", "symbol"][..]),
        ("comparison_exports", &["symbol"][..]),
    ] {
        let templates = table_templates(source, producer, variables)?;
        let calls: Vec<_> = source
            .calls
            .iter()
            .filter(|c| c.name == producer && c.owner.as_deref() != Some(producer))
            .collect();
        ensure!(!calls.is_empty(), "{producer}! has no rows");
        for call in calls {
            let parts = split(&call.args, ';');
            ensure!(parts.len() == 2, "{producer}! expects settings; dtype rows");
            let head = split(parts[0], ',');
            ensure!(head.len() == 2, "{producer}! expects two settings");
            let operations = if producer == "binary_exports" {
                let tokens = group(
                    head[1].first().context("missing operation tuple")?,
                    Delimiter::Parenthesis,
                )?;
                ensure!(head[1].len() == 1, "binary_exports!: malformed operation tuple");
                split(&tokens, ',').into_iter().map(name).collect::<Result<Vec<_>>>()?
            } else {
                vec![String::new()]
            };
            ensure!(!operations.is_empty(), "{producer}! has no operations");
            for row in split(parts[1], ',') {
                ensure!(
                    row.len() == 4,
                    "{producer}! expects tag => (type, slot), found {}",
                    display(row)
                );
                let pair = group(&row[3], Delimiter::Parenthesis)?;
                ensure!(split(&pair, ',').len() == 2, "{producer}! expects (type, slot)");
            }
            for dtype in tags(parts[1], true)? {
                for operation in &operations {
                    for template in &templates {
                        coverage.add(&template.resolve(&[("op", operation), ("symbol", &dtype)])?, decimals)?;
                    }
                }
            }
        }
    }
    for call in source.calls.iter().filter(|c| {
        c.name == "entry"
            && !matches!(
                c.owner.as_deref(),
                Some("entry" | "binary_exports" | "comparison_exports")
            )
    }) {
        coverage.add(
            &Expression::parse(selected_argument(&call.args)?)?.resolve(&[])?,
            decimals,
        )?;
    }
    Ok(())
}

fn typed_entries(
    source: &Source,
    coverage: &mut Coverage,
    decimals: &BTreeSet<String>,
    used: &mut BTreeSet<usize>,
) -> Result<()> {
    let templates = source.templates("entries", &["tag"], used)?;
    let calls: Vec<_> = source.calls.iter().filter(|call| call.name == "entries").collect();
    ensure!(!calls.is_empty(), "entries! has no dtype rows");
    for call in calls {
        for dtype in tags(&call.args, true)? {
            for template in &templates {
                coverage.add(&template.resolve(&[("tag", &dtype)])?, decimals)?;
            }
        }
    }
    Ok(())
}

fn where_entries(
    source: &Source,
    coverage: &mut Coverage,
    decimals: &BTreeSet<String>,
    used: &mut BTreeSet<usize>,
) -> Result<()> {
    let templates = source.templates("entries", &["mask", "tag"], used)?;
    for producer in ["values", "decimals"] {
        let tables = source.calls("entries", Some(producer));
        let calls: Vec<_> = source.calls.iter().filter(|call| call.name == producer).collect();
        ensure!(
            !tables.is_empty() && !calls.is_empty(),
            "{producer}! must bind masks to entries! dtype rows"
        );
        for table in tables {
            let parts = split(&table.args, ';');
            ensure!(
                parts.len() == 3 && split(parts[0], ',').len() == 2,
                "entries! expects mapper, plan; mask: type; dtype rows"
            );
            ensure!(
                display(parts[1]).replace(' ', "") == "$mask:$I",
                "{producer}!: unsupported entries! mask binding {}",
                display(parts[1])
            );
            let values = tags(parts[2], false)?;
            for call in &calls {
                for mask in tags(&call.args, false)? {
                    for dtype in &values {
                        for template in &templates {
                            coverage.add(&template.resolve(&[("mask", &mask), ("tag", dtype)])?, decimals)?;
                        }
                    }
                }
            }
        }
    }
    for call in source
        .calls
        .iter()
        .filter(|c| c.name == "entries" && !matches!(c.owner.as_deref(), Some("values" | "decimals")))
    {
        let parts = split(&call.args, ';');
        ensure!(
            parts.len() == 3 && split(parts[0], ',').len() == 2,
            "unsupported direct where entries! schema"
        );
        let masks = tags(parts[1], false)?;
        ensure!(masks.len() == 1, "entries! expects one mask");
        for dtype in tags(parts[2], false)? {
            for template in &templates {
                coverage.add(&template.resolve(&[("mask", &masks[0]), ("tag", &dtype)])?, decimals)?;
            }
        }
    }
    Ok(())
}

fn registered_decimals(source: &Source) -> Result<BTreeSet<String>> {
    let calls = source.calls("row", Some("registered_decimal_widths"));
    ensure!(
        !calls.is_empty(),
        "registered_decimal_widths! has no $row! declarations"
    );
    calls
        .into_iter()
        .map(|call| {
            let args = split(&call.args, ',');
            ensure!(
                call.variable && args.len() == 5 && args[..4].iter().all(|arg| matches!(*arg, [TokenTree::Literal(_)])),
                "unsupported registered_decimal_widths! row: {}",
                display(&call.args)
            );
            let tag = name(args[4])?;
            ensure!(
                tag.strip_prefix("decimal")
                    .is_some_and(|suffix| !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())),
                "expected registered decimal tag, found {tag}"
            );
            Ok(tag)
        })
        .collect()
}

fn special_prefix(
    source: &Source,
    coverage: &mut Coverage,
    decimals: &BTreeSet<String>,
    used: &mut BTreeSet<usize>,
) -> Result<()> {
    let calls = source.calls("registered_decimal_widths", None);
    ensure!(!calls.is_empty(), "missing registered_decimal_widths! callback");
    for call in calls {
        let callback = name(&call.args)?;
        for template in source.templates(&callback, &["tag"], used)? {
            for tag in decimals {
                coverage.add(&template.resolve(&[("tag", tag)])?, decimals)?;
            }
        }
    }
    Ok(())
}

fn inspect(source: &Source, family: &str, coverage: &mut Coverage, decimals: &BTreeSet<String>) -> Result<()> {
    let mut used = BTreeSet::new();
    let filename = Path::new(&source.path)
        .file_name()
        .and_then(|s| s.to_str())
        .context("source filename")?;
    for call in &source.calls {
        let supported = match (family, call.name.as_str()) {
            ("unary", "unary_table") => filename == "unary_exports.rs",
            ("unary", "backward_entries" | "grouped_entry") => {
                filename == "unary_exports.rs" && call.owner.as_deref() == Some("unary_table")
            }
            ("unary", "registered_decimal_widths") => filename == "special_prefix.rs" && call.owner.is_none(),
            ("binary", "binary_exports" | "comparison_exports" | "entry") => filename == "exports.rs",
            ("binary", "packet_entry") => filename == "exports.rs" && call.owner.as_deref() == Some("entry"),
            ("ternary", "entries") => matches!(
                filename,
                "ternary.rs" | "fma.rs" | "clamp.rs" | "backward.rs" | "transpose.rs"
            ),
            ("ternary", "values" | "decimals") => filename == "ternary.rs",
            _ => true,
        };
        ensure!(
            supported,
            "unsupported {}! table call in {}; update the table reader for this schema",
            call.name,
            call.owner.as_deref().unwrap_or("<direct>")
        );
    }
    match (family, filename) {
        ("unary", "unary_exports.rs") => unary(source, coverage, decimals, &mut used)?,
        ("unary", "backward_exports.rs") => source.variable("backward_entries", "name", &mut used)?,
        ("unary", "unary.rs") => source.variable("grouped_entry", "name", &mut used)?,
        ("unary", "special_prefix.rs") => special_prefix(source, coverage, decimals, &mut used)?,
        ("binary", "exports.rs") => binary(source, coverage, decimals, &mut used)?,
        ("binary", "accumulate.rs" | "backward.rs" | "division.rs" | "transpose.rs")
        | ("ternary", "backward.rs" | "transpose.rs") => selection_rows(source, coverage, decimals, &mut used)?,
        ("ternary", "ternary.rs") => where_entries(source, coverage, decimals, &mut used)?,
        ("ternary", "fma.rs" | "clamp.rs") => typed_entries(source, coverage, decimals, &mut used)?,
        _ => {}
    }
    for (index, selection) in source.selections.iter().enumerate() {
        if !used.contains(&index) {
            let expression = Expression::parse(&selection.value)?;
            ensure!(
                expression.variables().is_empty(),
                "unsupported selection producer {}: {}; update the table reader for this schema",
                selection.owner.as_deref().unwrap_or("<direct>"),
                display(&selection.value)
            );
            coverage.add(&expression.resolve(&[])?, decimals)?;
        }
    }
    Ok(())
}

fn files(path: &Path, output: &mut Vec<std::path::PathBuf>) -> Result<()> {
    for entry in fs::read_dir(path).with_context(|| format!("read {}", path.display()))? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            files(&path, output)?;
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            output.push(path);
        }
    }
    Ok(())
}

pub(super) fn read(root: &Path) -> Result<BTreeMap<String, Coverage>> {
    let decimal_path = "clumsy-compute/src/dtype/big_decimal.rs";
    let decimal_source = Source::parse(decimal_path, &fs::read_to_string(root.join(decimal_path))?)?;
    let decimals =
        registered_decimals(&decimal_source).with_context(|| format!("{decimal_path}: decimal registry schema"))?;
    let mut tables = BTreeMap::new();
    for family in POINTWISE {
        let mut paths = Vec::new();
        files(&root.join("clumsy-kernels").join(family).join("src"), &mut paths)?;
        paths.sort();
        let mut coverage = Coverage::default();
        for path in paths {
            let relative = path.strip_prefix(root)?.display().to_string();
            let source = Source::parse(&relative, &fs::read_to_string(&path)?)?;
            inspect(&source, family, &mut coverage, &decimals)
                .with_context(|| format!("{relative}: selection table schema"))?;
        }
        tables.insert(family.into(), coverage);
    }
    Ok(tables)
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNARY: &str = r#"
        macro_rules! unary_table {
            ($($row:tt)*) => {
                unary_table!(@entry $name, $op);
                backward_entries!($backward, $op, $ty, $parameter, $name, $value => $construct);
                unary::grouped_entry!($grouped, $ty, $parameter, $name, $value => $construct);
                #[clumsy_compute::kernel(selection=$name)] fn emit() {}
            };
        }
        unary_table! {
            clumsy_native_f32: (Native, f32, ()), () => Native, self => (); unswitch, grouped, forward_only;
        }
        #[cfg(feature="bigdecimal")]
        unary_table! {
            clumsy_decimal_only_decimal128: (DecimalOnly, Decimal<3>, ()),
                () => DecimalOnly, self => (); unswitch, none, backward ["" => Decimal<3> => map];
        }
        #[kernel(selection=clumsy_direct_f64)] fn extra() {}
    "#;

    const BINARY: &str = r#"
        macro_rules! packet_entry { () => { #[kernel(selection=$name)] fn packet() {} }; }
        macro_rules! entry { () => {
            entry!($packet,$op,$ty,$ty,$out,$name,$name,$slot);
            packet_entry!($packet,$op,$ty,$out,$name);
            #[kernel(selection=$selector)] fn emit() {}
        }; }
        macro_rules! binary_exports { () => {
            entry!($packet,$op,$ty,$ty,[<clumsy_ $op:snake _ $symbol>],$slot);
        }; }
        macro_rules! comparison_exports { () => {
            entry!($packet,Compare,$ty,u8,[<clumsy_ordered_equal_ $symbol>],$slot);
        }; }
        binary_exports!(packet,(Add,NewOp); f32=>(f32,0));
        #[cfg(feature="bigdecimal")]
        binary_exports!(scalar,(DecimalOnly); decimal128=>(Decimal<3>,0));
        comparison_exports!(packet,scalar; f64=>(f64,0));
        entry!(packet,BitAnd,u8,u8,clumsy_bitand_u8,0);
        entry!(scalar,Add,BF16,f32,BF16,clumsy_add_bf16_f32_bf16,clumsy_add_bf16,0);
    "#;

    const WHERE: &str = r#"
        macro_rules! entries { () => {
            #[kernel(selection=[<clumsy_where_ $mask _ $tag>])] fn emit() {}
        }; }
        macro_rules! values { () => { entries!(map_packets,plan_packets;$mask:$I;f64:f64); }; }
        macro_rules! decimals { () => { entries!(map,plan;$mask:$I;decimal128:Decimal<3>); }; }
        values!(u8:u8,u16:u16);
        #[cfg(feature="bigdecimal")]
        decimals!(i64:i64);
    "#;

    const ROWS: &str = r#"
        macro_rules! entries {
            ($saved:ty, $name:ident, $selection:ident, $g:ident => $value:expr) => {
                #[kernel(selection=$selection)] fn emit() {}
            };
        }
        entries!(f32, clumsy_first_backward_f32, clumsy_first_f32, g => g);
        entries!(Pair<BF16, f64>, clumsy_second_backward_bf16_f64, clumsy_second_bf16, g => g.to_f64());
    "#;

    fn parse(family: &str, path: &str, text: &str) -> Result<Coverage> {
        let source = Source::parse(path, text)?;
        let mut coverage = Coverage::default();
        inspect(
            &source,
            family,
            &mut coverage,
            &["decimal128".into(), "decimal512".into()].into(),
        )
        .with_context(|| path.to_owned())?;
        Ok(coverage)
    }

    fn set(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|value| (*value).into()).collect()
    }

    #[test]
    fn decimal_only_unary_operations_and_direct_selections_are_included() {
        let coverage = parse("unary", "unary_exports.rs", UNARY).unwrap();
        assert_eq!(
            coverage.kernels,
            set(&["kernel-native", "kernel-decimal-only", "kernel-direct"])
        );
        assert_eq!(coverage.dtypes, set(&["dtype-f32", "dtype-f64"]));
    }

    #[test]
    fn binary_operations_come_from_tables_and_mixed_entries_use_the_selector() {
        let coverage = parse("binary", "exports.rs", BINARY).unwrap();
        assert_eq!(
            coverage.kernels,
            set(&[
                "kernel-add",
                "kernel-new-op",
                "kernel-decimal-only",
                "kernel-ordered-equal",
                "kernel-bitand"
            ])
        );
        assert_eq!(
            coverage.dtypes,
            set(&["dtype-f32", "dtype-f64", "dtype-u8", "dtype-bf16"])
        );
        let changed = BINARY.replace("clumsy_ordered_equal_", "clumsy_new_comparison_");
        let coverage = parse("binary", "exports.rs", &changed).unwrap();
        assert!(coverage.kernels.contains("kernel-new-comparison"));
        assert!(!coverage.kernels.contains("kernel-ordered-equal"));
    }

    #[test]
    fn where_masks_are_operations_and_values_are_dtypes() {
        let coverage = parse("ternary", "ternary.rs", WHERE).unwrap();
        assert_eq!(
            coverage.kernels,
            set(&["kernel-where-u8", "kernel-where-u16", "kernel-where-i64"])
        );
        assert_eq!(coverage.dtypes, set(&["dtype-f64"]));
    }

    #[test]
    fn entry_macros_are_file_local_and_prefixes_are_read_from_source() {
        for (file, prefix) in [("fma.rs", "first_operation"), ("clamp.rs", "second_operation")] {
            let text = format!(
                r#"
                macro_rules! entries {{ () => {{
                    #[kernel(selection=[<clumsy_{prefix}_ $tag>])] fn emit() {{}}
                }}; }}
                entries!(bf16=>BF16,f32=>f32);
            "#
            );
            let coverage = parse("ternary", file, &text).unwrap();
            assert_eq!(
                coverage.kernels,
                set(&[&format!("kernel-{}", prefix.replace('_', "-"))])
            );
            assert_eq!(coverage.dtypes, set(&["dtype-bf16", "dtype-f32"]));
        }
    }

    #[test]
    fn row_selections_are_read_from_the_position_the_rule_declares() {
        for (family, file) in [("binary", "backward.rs"), ("ternary", "transpose.rs")] {
            let coverage = parse(family, file, ROWS).unwrap();
            assert_eq!(coverage.kernels, set(&["kernel-first", "kernel-second"]));
            assert_eq!(coverage.dtypes, set(&["dtype-f32", "dtype-bf16"]));
        }
        let moved = ROWS.replace("$name:ident, $selection:ident", "$selection:ident, $name:ident");
        let coverage = parse("binary", "backward.rs", &moved).unwrap();
        assert_eq!(
            coverage.kernels,
            set(&["kernel-first-backward", "kernel-second-backward-bf16"])
        );
        assert_eq!(coverage.dtypes, set(&["dtype-f32", "dtype-f64"]));
    }

    #[test]
    fn decimal_registry_and_prefix_callbacks_do_not_add_native_dtypes() {
        let source = Source::parse(
            "registry.rs",
            r#"
            macro_rules! registered_decimal_widths { ($row:ident) => {
                $row!(3,9,10,15,decimal128); $row!(15,33,46,33,decimal512);
            }; }
        "#,
        )
        .unwrap();
        assert_eq!(
            registered_decimals(&source).unwrap(),
            set(&["decimal128", "decimal512"])
        );
        let coverage = parse(
            "unary",
            "special_prefix.rs",
            r#"
            macro_rules! registered { () => {
                #[kernel(selection=[<clumsy_log_gamma_coefficient_ $tag>])] fn first() {}
                #[kernel(selection=[<clumsy_zeta_coefficient_ $tag>])] fn second() {}
            }; }
            registered_decimal_widths!(registered);
        "#,
        )
        .unwrap();
        assert_eq!(
            coverage.kernels,
            set(&["kernel-log-gamma-coefficient", "kernel-zeta-coefficient"])
        );
        assert!(coverage.dtypes.is_empty());
    }

    #[test]
    fn unsupported_and_stale_schemas_fail_with_source_context() {
        for (family, file, text, expected) in [
            (
                "unary",
                "unary_exports.rs",
                UNARY.replace("clumsy_native_f32:", "clumsy_native_f32 =>"),
                "declaration",
            ),
            (
                "binary",
                "exports.rs",
                BINARY.replace("f32=>(f32,0)", "f32=>f32"),
                "Parenthesis",
            ),
            (
                "binary",
                "exports.rs",
                BINARY.replace("clumsy_bitand_u8,0", "clumsy_bitand_u8,extra,0"),
                "6 or 8",
            ),
            (
                "ternary",
                "ternary.rs",
                WHERE.replace("$mask:$I", "$different:$I"),
                "mask binding",
            ),
            (
                "binary",
                "backward.rs",
                ROWS.replace("$selection:ident,", "$selection:path,"),
                "$selection:ident",
            ),
            (
                "binary",
                "backward.rs",
                ROWS.replace(", clumsy_first_f32, g => g", ""),
                "row has no selection",
            ),
            (
                "ternary",
                "transpose.rs",
                ROWS.replace("};\n        }", "}; () => {};\n        }"),
                "exactly one rule",
            ),
            (
                "unary",
                "unknown.rs",
                "macro_rules! unknown { () => { #[kernel(selection=$new)] fn f() {} }; }".into(),
                "unknown",
            ),
            (
                "unary",
                "moved.rs",
                "unary_table! { clumsy_extra_f32: (Op, f32, ()), () => Op, self => (); direct, none, forward_only; }"
                    .into(),
                "unsupported unary_table",
            ),
            (
                "unary",
                "direct.rs",
                "#[kernel(selection=concat!(clumsy_new, _f32))] fn f() {}".into(),
                "unsupported selection schema",
            ),
        ] {
            let error = format!("{:#}", parse(family, file, &text).unwrap_err());
            assert!(error.contains(file) && error.contains(expected), "{error}");
        }
    }
}
