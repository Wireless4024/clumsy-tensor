use clumsy_nn_macros::Constructor;

#[derive(Debug, PartialEq)]
struct Evaluator(u8);
impl Default for Evaluator {
    fn default() -> Self {
        Self(7)
    }
}

#[test]
fn required_fields_keep_their_order_and_marked_fields_use_their_type_default() {
    #[derive(Constructor)]
    struct Config {
        hidden_size: usize,
        #[ctor(default)]
        evaluator: Evaluator,
        intermediate_size: usize,
    }
    let mut config = Config::new(16, 24);
    assert_eq!((config.hidden_size, config.intermediate_size), (16, 24));
    assert_eq!(config.evaluator, Evaluator(7));
    config.evaluator = Evaluator(9);
    assert_eq!(config.evaluator, Evaluator(9));

    #[derive(Constructor)]
    struct Required {
        value: Evaluator,
    }
    assert_eq!(Required::new(Evaluator(3)).value, Evaluator(3));

    #[derive(Constructor)]
    struct Defaults {
        #[ctor(default)]
        evaluator: Evaluator,
    }
    assert_eq!(Defaults::new().evaluator, Evaluator(7));

    #[derive(Constructor)]
    struct Empty {}
    let _: Empty = Empty::new();
}

#[test]
fn generics_preserve_existing_constraints_and_default_only_the_marked_field_types() {
    struct Label(&'static str);
    impl AsRef<str> for Label {
        fn as_ref(&self) -> &str {
            self.0
        }
    }
    #[derive(Constructor)]
    struct Config<'a, T, U, const N: usize = 2>
    where
        T: AsRef<str>,
    {
        label: &'a T,
        bytes: [u8; N],
        #[ctor(default)]
        values: Vec<T>,
        #[ctor(default)]
        evaluator: U,
    }
    let label = Label("mlp");
    let config = Config::<Label, Evaluator>::new(&label, [2, 3]);
    assert_eq!(config.label.as_ref(), "mlp");
    assert_eq!(config.bytes, [2, 3]);
    assert!(config.values.is_empty());
    assert_eq!(config.evaluator, Evaluator(7));
}
