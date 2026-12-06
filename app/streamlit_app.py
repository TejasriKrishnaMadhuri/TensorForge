"""TensorForge Playground — interactive deep-learning framework demo."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorforge.tensor import Tensor
from tensorforge.engine import Trainer
from tensorforge.data import DataLoader, TensorDataset
from tensorforge.nn import (
    Linear,
    MSELoss,
    Sequential,
    TransformerLanguageModel,
    CrossEntropyLoss,
)
from tensorforge.optim import Adam


st.set_page_config(
    page_title="TensorForge Playground",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
        <style>
    :root {
        color-scheme: dark;
        --tf-bg: #0B1020;
        --tf-panel: #111B2E;
        --tf-panel-raised: #17243A;
        --tf-cyan: #38BDF8;
        --tf-violet: #8B5CF6;
        --tf-text: #F1F5F9;
        --tf-muted: #B8C7D9;
        --tf-border: #26364D;
    }
    .stApp { background: var(--tf-bg); color: var(--tf-text); }
    [data-testid="stAppViewContainer"] { background: var(--tf-bg); }
    [data-testid="stHeader"] { background: rgba(11,16,32,.92); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1480px; }
    [data-testid="stSidebar"] {
        background: #0D1729;
        border-right: 1px solid var(--tf-border);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        color: var(--tf-text); letter-spacing: -.04em;
    }
    [data-testid="stSidebar"] hr { border-color: var(--tf-border); }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: var(--tf-muted); font-weight: 600;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        color: var(--tf-cyan);
    }
    h1, h2, h3, h4 { color: var(--tf-text); letter-spacing: -.035em; }
    h1 { font-weight: 750; }
    p, li { color: #CBD5E1; }
    [data-testid="stCaptionContainer"], .muted { color: var(--tf-muted) !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #15233A, #101A2D);
        border: 1px solid var(--tf-border);
        padding: 1rem 1.15rem;
        border-radius: 14px;
    }
    [data-testid="stMetricLabel"] { color: var(--tf-muted); }
    [data-testid="stMetricValue"] { color: var(--tf-text); font-weight: 750; }
    [data-testid="stMetricDelta"] { color: var(--tf-cyan); }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(110deg, #0EA5E9, #38BDF8);
        color: #071321; border: 0; border-radius: 10px;
        font-weight: 700; transition: all .18s ease;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(110deg, #38BDF8, #7DD3FC);
        color: #071321; border: 0; transform: translateY(-1px);
        box-shadow: 0 5px 22px rgba(56,189,248,.18);
    }
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stTextArea"] textarea {
        background: #111B2E; color: var(--tf-text);
        border-color: var(--tf-border); border-radius: 9px;
    }
    [data-testid="stSlider"] [role="slider"] { border-color: var(--tf-cyan); }
    [data-testid="stExpander"] {
        background: #111B2E; border: 1px solid var(--tf-border);
        border-radius: 12px;
    }
    [data-testid="stTabs"] [role="tab"] { color: var(--tf-muted); }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: var(--tf-cyan); }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--tf-border); }
    [data-testid="stCode"], pre, code { border-radius: 10px; }
    hr { border-color: var(--tf-border); }
    .hero {
        padding: 2rem 2.2rem;
        border: 1px solid #29435F;
        border-radius: 18px;
        background: radial-gradient(ellipse at 90% 10%, rgba(139,92,246,.18), transparent 38%),
                    linear-gradient(115deg, #14243B, #10263A 65%, #14213A);
        margin-bottom: 1.6rem;
        box-shadow: 0 16px 45px rgba(0,0,0,.16);
    }
    .eyebrow { text-transform: uppercase; letter-spacing: .16em; font-size: .72rem;
        font-weight: 750; color: var(--tf-cyan); }
    .hero h1 { margin: .4rem 0; font-size: 2.6rem; color: #F8FAFC; }
    .hero p { color: #CBD5E1; }
    @media (max-width: 768px) {
        .block-container { padding-top: 1rem; }
        .hero { padding: 1.3rem; }
        .hero h1 { font-size: 2rem; }
    }

    /* TENSORFORGE_VISUAL_HIERARCHY */
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"],
    [data-testid="stMarkdownContainer"] small {
        color: #B8C7D9 !important;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: #D5DFEB;
        line-height: 1.65;
    }
    [data-testid="stMarkdownContainer"] h2 {
        color: #F1F5F9;
        font-size: 1.62rem;
        font-weight: 760;
        letter-spacing: -0.025em;
        margin-top: 1.7rem;
        margin-bottom: 0.75rem;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid #26364D;
    }
    [data-testid="stMarkdownContainer"] h3 {
        color: #E2EAF4;
        font-size: 1.22rem;
        font-weight: 720;
        margin-top: 1.25rem;
    }
    [data-testid="stMarkdownContainer"] h4 {
        color: #D5DFEB;
        font-weight: 700;
    }
    </style>
    </style>
    """,
    unsafe_allow_html=True,
)


def page_header(title: str, description: str) -> None:
    st.markdown(f"## {title}")
    st.caption(description)


def overview_page() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">From tensors to transformers</div>
            <h1>TensorForge Playground</h1>
            <p>
                An interactive environment for exploring a neural-network
                framework implemented from scratch with Python and NumPy.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


    # TENSORFORGE_OVERVIEW_ARCHITECTURE_VIZ
    st.subheader("How TensorForge works")
    architecture_steps = [
        ("01 · TENSOR", "NumPy-backed data"),
        ("02 · AUTOGRAD", "Computational graphs"),
        ("03 · MODULES", "Layers and Transformer"),
        ("04 · OPTIMIZERS", "SGD and Adam"),
        ("05 · TRAINER", "Batches and evaluation"),
    ]
    architecture_cards = [
        f"<div style='flex:1;min-width:135px;padding:15px 12px;"
        f"border:1px solid #34506B;border-radius:12px;"
        f"background:linear-gradient(145deg,#17243A,#111B2E);"
        f"text-align:center;'>"
        f"<div style='font-size:11px;font-weight:800;color:#38BDF8;"
        f"letter-spacing:.7px;'>{heading}</div>"
        f"<div style='font-size:13px;color:#F1F5F9;margin-top:8px;'>"
        f"{detail}</div></div>"
        for heading, detail in architecture_steps
    ]
    st.markdown(
        "<div style='display:flex;flex-wrap:wrap;align-items:center;"
        "gap:9px;margin:12px 0;'>"
        + "<span style='color:#38BDF8;font-size:18px;'>→</span>".join(
            architecture_cards
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Conceptual framework flow: tensors build computation graphs, "
        "modules compose models, optimizers update parameters, and the "
        "training engine coordinates learning."
    )

    st.subheader("Framework at a glance")
    a, b, c, d = st.columns(4)
    a.metric("Test suite", "414 passed")
    b.metric("Core phases", "9 complete")
    c.metric("Backend", "NumPy / CPU")
    d.metric("Transformer", "Implemented")

    st.divider()
    st.subheader("Explore the framework")

    cards = [
        ("01 · Tensor Laboratory", "Inspect tensor operations and automatic differentiation."),
        ("02 · Training Laboratory", "Train regression and Transformer models."),
        ("03 · Model Explorer", "Inspect model parameters and architecture."),
        ("04 · Benchmark Centre", "Measure real CPU operation timings."),
    ]

    for left, right in zip(st.columns(2), st.columns(2)):
        pass

    for index in range(0, len(cards), 2):
        columns = st.columns(2)
        for column, (heading, description) in zip(
            columns, cards[index:index + 2]
        ):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{heading}**")
                    st.write(description)

    st.divider()
    st.subheader("Implementation stack")
    st.write(
        "Python · NumPy · Custom autograd engine · Neural-network modules · "
        "SGD and Adam optimizers · Mini-batch data loading · Transformer decoder"
    )

    st.caption(
        f"Python {platform.python_version()}  ·  "
        f"NumPy {np.__version__}  ·  "
        "TensorForge 0.1.0"
    )


def tensor_lab_page() -> None:
    page_header(
        "Tensor Laboratory",
        "Experiment with TensorForge arithmetic, tensor shapes, broadcasting, and reverse-mode autodifferentiation.",
    )

    st.subheader("1. Scalar automatic differentiation")
    st.write("Explore the function: y = x² + 3x")

    x_value = st.slider("Input value (x)", -5.0, 5.0, 2.0, 0.5)

    x = Tensor(float(x_value), requires_grad=True)
    y = x * x + 3.0 * x
    y.backward()

    left, right, third = st.columns(3)
    left.metric("Input (x)", f"{x_value:.2f}")
    right.metric("Output (y)", f"{y.item():.4f}")
    third.metric("TensorForge gradient", f"{x.grad.item():.4f}")

    expected_gradient = 2.0 * x_value + 3.0
    st.caption(
        f"Analytical derivative: 2x + 3 = {expected_gradient:.4f}. "
        f"Difference: {abs(x.grad.item() - expected_gradient):.8f}"
    )


    # TENSORFORGE_INTERACTIVE_GRADIENT_VIZ
    st.divider()
    st.subheader("Interactive function and gradient")
    st.caption(
        "The curve shows y = x² + 3x. Move the input slider above "
        "to inspect the current point and its TensorForge gradient."
    )

    graph_x = np.linspace(-5.0, 5.0, 161)
    graph_y = graph_x ** 2 + 3.0 * graph_x
    graph_y_min, graph_y_max = -5.0, 45.0
    graph_width, graph_height = 720, 270
    graph_left, graph_right = 42.0, 14.0
    graph_top, graph_bottom = 16.0, 32.0

    def graph_sx(value):
        return graph_left + (float(value) + 5.0) / 10.0 * (
            graph_width - graph_left - graph_right
        )

    def graph_sy(value):
        return graph_top + (graph_y_max - float(value)) / (
            graph_y_max - graph_y_min
        ) * (graph_height - graph_top - graph_bottom)

    graph_points = " ".join(
        f"{graph_sx(gx):.1f},{graph_sy(gy):.1f}"
        for gx, gy in zip(graph_x, graph_y)
    )
    tangent_x1 = max(-5.0, x_value - 0.8)
    tangent_x2 = min(5.0, x_value + 0.8)
    tangent_y1 = y.item() + x.grad.item() * (tangent_x1 - x_value)
    tangent_y2 = y.item() + x.grad.item() * (tangent_x2 - x_value)

    graph_svg = (
        f"<svg viewBox='0 0 {graph_width} {graph_height}' "
        f"role='img' aria-label='Function curve and local gradient' "
        f"style='width:100%;height:auto;background:#111B2E;"
        f"border:1px solid #26364D;border-radius:12px;'>"
        f"<line x1='{graph_left}' y1='{graph_sy(0):.1f}' "
        f"x2='{graph_width-graph_right}' y2='{graph_sy(0):.1f}' "
        f"stroke='#52647C'/>"
        f"<line x1='{graph_sx(0):.1f}' y1='{graph_top}' "
        f"x2='{graph_sx(0):.1f}' y2='{graph_height-graph_bottom}' "
        f"stroke='#52647C'/>"
        f"<polyline points='{graph_points}' fill='none' "
        f"stroke='#38BDF8' stroke-width='3' "
        f"stroke-linejoin='round'/>"
        f"<line x1='{graph_sx(tangent_x1):.1f}' "
        f"y1='{graph_sy(tangent_y1):.1f}' "
        f"x2='{graph_sx(tangent_x2):.1f}' "
        f"y2='{graph_sy(tangent_y2):.1f}' "
        f"stroke='#A78BFA' stroke-width='2.5' "
        f"stroke-dasharray='6 5'/>"
        f"<line x1='{graph_sx(x_value):.1f}' "
        f"y1='{graph_sy(0):.1f}' "
        f"x2='{graph_sx(x_value):.1f}' "
        f"y2='{graph_sy(y.item()):.1f}' "
        f"stroke='#A78BFA' stroke-dasharray='4 4'/>"
        f"<circle cx='{graph_sx(x_value):.1f}' "
        f"cy='{graph_sy(y.item()):.1f}' r='6' "
        f"fill='#A78BFA' stroke='#F1F5F9' stroke-width='2'/>"
        f"<text x='42' y='258' fill='#B8C7D9' font-size='11'>x = -5</text>"
        f"<text x='630' y='258' fill='#B8C7D9' font-size='11'>x = 5</text>"
        f"</svg>"
    )
    st.markdown(graph_svg, unsafe_allow_html=True)
    graph_a, graph_b, graph_c = st.columns(3)
    graph_a.metric("Selected x", f"{x_value:.2f}")
    graph_b.metric("Function y", f"{y.item():.4f}")
    graph_c.metric("Local gradient", f"{x.grad.item():.4f}")
    st.caption(
        "Cyan: function curve · Violet dashed: local tangent · "
        "Marker: selected input and output. The gradient is obtained "
        "through TensorForge reverse-mode autodifferentiation."
    )

    with st.expander("Inspect the computation"):
        st.code(
            "x = Tensor(value, requires_grad=True)\n"
            "y = x * x + 3.0 * x\n"
            "y.backward()\n"
            "gradient = x.grad.item()",
            language="python",
        )
        st.code(repr(y.data))
        st.code(repr(x.grad.data))

    st.divider()
    st.subheader("2. Broadcasting and gradient accumulation")
    st.write(
        "Add a matrix to a vector. Backpropagation accumulates each "
        "vector element's contribution across the matrix rows."
    )

    matrix = Tensor(np.ones((2, 3)), requires_grad=True)
    vector = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    broadcast_output = matrix + vector
    broadcast_output.backward(Tensor(np.ones((2, 3))))

    first, second = st.columns(2)
    with first:
        st.markdown("**Input matrix**")
        st.code(repr(matrix.data))
        st.markdown("**Input vector**")
        st.code(repr(vector.data))

    with second:
        st.markdown("**Broadcasted result**")
        st.code(repr(broadcast_output.data))
        st.markdown("**Vector gradient**")
        st.code(repr(vector.grad.data))
        st.caption("Each vector gradient is 2 because it contributes to two rows.")

    with st.expander("Inspect broadcasting implementation usage"):
        st.code(
            "matrix = Tensor(np.ones((2, 3)), requires_grad=True)\n"
            "vector = Tensor([1.0, 2.0, 3.0], requires_grad=True)\n"
            "output = matrix + vector\n"
            "output.backward(Tensor(np.ones((2, 3))))",
            language="python",
        )
        st.code(repr(matrix.grad.data))

    st.divider()
    st.subheader("3. Tensor operation explorer")

    operation = st.selectbox(
        "Choose an operation",
        [
            "Addition",
            "Subtraction",
            "Element-wise multiplication",
            "Matrix multiplication",
            "Mean reduction",
            "Transpose",
        ],
    )

    left_values = Tensor([[1.0, 2.0], [3.0, 4.0]])
    right_values = Tensor([[5.0, 6.0], [7.0, 8.0]])

    operations = {
        "Addition": lambda: left_values + right_values,
        "Subtraction": lambda: left_values - right_values,
        "Element-wise multiplication": lambda: left_values * right_values,
        "Matrix multiplication": lambda: left_values @ right_values,
        "Mean reduction": lambda: left_values.mean(),
        "Transpose": lambda: left_values.T,
    }

    result = operations[operation]()

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("**Left tensor**")
        st.code(repr(left_values.data))
    with col_b:
        st.markdown("**Right tensor**")
        st.code(repr(right_values.data))
    with col_c:
        st.markdown("**Result**")
        st.code(repr(result.data))

    st.caption(
        f"Operation: {operation} · "
        f"Output shape: {result.shape} · "
        f"Data type: {result.dtype}"
    )

    st.success(
        "All results above are computed by TensorForge's own Tensor "
        "implementation and autograd engine."
    )


def training_page() -> None:
    page_header(
        "Training Laboratory",
        "Train actual TensorForge models and inspect their learning behaviour.",
    )

    experiment = st.selectbox(
        "Choose a training experiment",
        ["Linear regression", "Transformer next-token prediction"],
    )

    default_epochs = 80 if experiment == "Linear regression" else 60
    default_lr = 0.03 if experiment == "Linear regression" else 0.01

    left, right = st.columns(2)
    with left:
        epochs = st.slider(
            "Training epochs",
            min_value=10,
            max_value=100,
            value=default_epochs,
            step=10,
        )
    with right:
        learning_rate = st.number_input(
            "Learning rate",
            min_value=0.001,
            max_value=0.1,
            value=default_lr,
            step=0.001,
            format="%.3f",
        )

    st.caption(
        "Both experiments use deterministic synthetic datasets, "
        "mini-batch training, Adam optimization, and a held-out validation set."
    )

    def render_loss_chart(train_values, validation_values) -> None:
        width, height = 760, 280
        left_pad, right_pad = 65, 20
        top_pad, bottom_pad = 20, 42
        plot_width = width - left_pad - right_pad
        plot_height = height - top_pad - bottom_pad

        all_values = [
            float(value)
            for value in list(train_values) + list(validation_values)
            if value is not None
        ]

        maximum = max(all_values)
        minimum = min(all_values)
        span = maximum - minimum
        if span < 1e-12:
            span = max(abs(maximum), 1.0)

        def coordinates(values):
            points = []
            count = len(values)
            for index, value in enumerate(values):
                x = left_pad + (
                    index / max(count - 1, 1)
                ) * plot_width
                y = top_pad + (
                    1.0 - (float(value) - minimum) / span
                ) * plot_height
                points.append(f"{x:.1f},{y:.1f}")
            return " ".join(points)

        grid = []
        for index in range(5):
            y = top_pad + index * plot_height / 4
            grid.append(
                f'<line x1="{left_pad}" y1="{y:.1f}" '
                f'x2="{width-right_pad}" y2="{y:.1f}" '
                'stroke="currentColor" opacity=".15" />'
            )

        train_points = coordinates(train_values)
        validation_points = coordinates(validation_values)

        svg = f"""
        <svg viewBox="0 0 {width} {height}"
             width="100%" role="img"
             aria-label="Training and validation loss curves">
            {''.join(grid)}
            <polyline points="{train_points}"
                fill="none" stroke="#3987db"
                stroke-width="3" stroke-linejoin="round"
                stroke-linecap="round" />
            <polyline points="{validation_points}"
                fill="none" stroke="#16a085"
                stroke-width="3" stroke-linejoin="round"
                stroke-linecap="round" />
            <text x="{left_pad}" y="{height-12}"
                fill="currentColor" font-size="12">Epoch 1</text>
            <text x="{width-right_pad}" y="{height-12}"
                fill="currentColor" font-size="12"
                text-anchor="end">Epoch {len(train_values)}</text>
            <text x="12" y="16" fill="currentColor"
                font-size="12">Loss</text>
            <text x="{left_pad+8}" y="{top_pad+15}"
                fill="#3987db" font-size="12">Training</text>
            <text x="{left_pad+100}" y="{top_pad+15}"
                fill="#16a085" font-size="12">Validation</text>
        </svg>
        """
        st.markdown(svg, unsafe_allow_html=True)

    if st.button("Run training", type="primary", use_container_width=True):
        with st.spinner("Training the TensorForge model..."):
            if experiment == "Linear regression":
                x_values = np.linspace(-2.0, 2.0, 80).reshape(-1, 1)
                y_values = 3.0 * x_values + 1.5

                train_dataset = TensorDataset(
                    Tensor(x_values[:64]),
                    Tensor(y_values[:64]),
                )
                validation_dataset = TensorDataset(
                    Tensor(x_values[64:]),
                    Tensor(y_values[64:]),
                )

                train_loader = DataLoader(
                    train_dataset,
                    batch_size=8,
                    shuffle=True,
                    seed=42,
                )
                validation_loader = DataLoader(
                    validation_dataset,
                    batch_size=8,
                )

                model = Sequential(Linear(1, 1, seed=42))
                optimizer = Adam(model.parameters(), lr=learning_rate)

                trainer = Trainer(
                    model=model,
                    optimizer=optimizer,
                    loss_fn=MSELoss(),
                )

                history = trainer.fit(
                    train_loader,
                    epochs=epochs,
                    validation_loader=validation_loader,
                )

                result = {
                    "experiment": experiment,
                    "history": history,
                    "epochs": epochs,
                    "train_samples": len(train_dataset),
                    "validation_samples": len(validation_dataset),
                    "weight": model[0].weight.item(),
                    "bias": model[0].bias.item(),
                }

            else:
                vocab_size = 4
                sequence_length = 8

                def make_sequences(sample_count):
                    starts = np.arange(sample_count) % vocab_size
                    positions = np.arange(sequence_length + 1)
                    sequences = (
                        starts[:, None] + positions[None, :]
                    ) % vocab_size
                    return (
                        sequences[:, :-1].astype(np.int64),
                        sequences[:, 1:].astype(np.int64),
                    )

                train_inputs, train_targets = make_sequences(64)
                val_inputs, val_targets = make_sequences(16)

                train_dataset = TensorDataset(
                    Tensor(train_inputs),
                    Tensor(train_targets),
                )
                validation_dataset = TensorDataset(
                    Tensor(val_inputs),
                    Tensor(val_targets),
                )

                train_loader = DataLoader(
                    train_dataset,
                    batch_size=8,
                    shuffle=True,
                    seed=42,
                )
                validation_loader = DataLoader(
                    validation_dataset,
                    batch_size=8,
                )

                model = TransformerLanguageModel(
                    vocab_size=vocab_size,
                    embedding_dim=8,
                    num_heads=2,
                    num_layers=1,
                    max_length=sequence_length,
                    feedforward_dim=16,
                    seed=42,
                )

                cross_entropy = CrossEntropyLoss()

                def next_token_loss(logits, targets):
                    batch_size, steps, classes = logits.shape
                    flat_logits = logits.reshape(
                        batch_size * steps, classes
                    )
                    flat_targets = targets.reshape(batch_size * steps)
                    return cross_entropy(flat_logits, flat_targets)

                optimizer = Adam(model.parameters(), lr=learning_rate)
                trainer = Trainer(
                    model=model,
                    optimizer=optimizer,
                    loss_fn=next_token_loss,
                )

                history = trainer.fit(
                    train_loader,
                    epochs=epochs,
                    validation_loader=validation_loader,
                )

                sample = Tensor(
                    np.array([[0, 1, 2, 3, 0, 1, 2, 3]])
                )
                model.eval()
                predictions = model(sample).numpy().argmax(axis=-1)

                result = {
                    "experiment": experiment,
                    "history": history,
                    "epochs": epochs,
                    "train_samples": len(train_dataset),
                    "validation_samples": len(validation_dataset),
                    "parameters": sum(
                        parameter.size for parameter in model.parameters()
                    ),
                    "input_tokens": sample.numpy()[0].tolist(),
                    "predicted_tokens": predictions[0].tolist(),
                }

            st.session_state["tensorforge_training_result"] = result

    result = st.session_state.get("tensorforge_training_result")

    if result is not None and result["experiment"] == experiment:
        history = result["history"]

        st.divider()
        st.subheader("Training results")

        first, second, third = st.columns(3)
        first.metric("Training samples", result["train_samples"])
        second.metric("Validation samples", result["validation_samples"])
        third.metric("Epochs completed", result["epochs"])

        render_loss_chart(
            history["train_loss"],
            history["validation_loss"],
        )

        metric_a, metric_b = st.columns(2)
        metric_a.metric(
            "Initial training loss",
            f"{history['train_loss'][0]:.6f}",
        )
        metric_b.metric(
            "Final training loss",
            f"{history['train_loss'][-1]:.6f}",
            delta=f"{history['train_loss'][-1] - history['train_loss'][0]:.6f}",
            delta_color="inverse",
        )

        validation_loss = history["validation_loss"][-1]
        st.metric(
            "Final validation loss",
            f"{validation_loss:.6f}",
        )

        if experiment == "Linear regression":
            st.subheader("Learned regression parameters")
            first, second = st.columns(2)
            first.metric("Learned weight", f"{result['weight']:.4f}")
            second.metric("Learned bias", f"{result['bias']:.4f}")
            st.caption(
                "Target relationship: y = 3x + 1.5. "
                "Compare the learned parameters with the target values."
            )
        else:
            st.subheader("Next-token prediction")
            first, second = st.columns(2)
            first.markdown("**Input tokens**")
            first.code(str(result["input_tokens"]))
            second.markdown("**Predicted next tokens**")
            second.code(str(result["predicted_tokens"]))
            st.metric("Trainable parameters", result["parameters"])
            st.caption(
                "The model learns a repeating four-token sequence "
                "using causal self-attention."
            )


def model_page() -> None:
    from tensorforge.nn import ReLU

    page_header(
        "Model Explorer",
        "Explore real TensorForge architectures, registered modules, "
        "parameter shapes, and model complexity.",
    )

    architecture = st.selectbox(
        "Select an architecture",
        ["Regression MLP", "Decoder-only Transformer"],
    )

    if architecture == "Regression MLP":
        model = Sequential(
            Linear(4, 8, seed=42),
            ReLU(),
            Linear(8, 3, seed=43),
        )
        description = (
            "A compact feed-forward network mapping four input features "
            "to three output values through a hidden layer."
        )
        input_shape = "(batch, 4)"
        output_shape = "(batch, 3)"
    else:
        model = TransformerLanguageModel(
            vocab_size=32,
            embedding_dim=16,
            num_heads=4,
            num_layers=2,
            max_length=64,
            feedforward_dim=32,
            seed=42,
        )
        description = (
            "A decoder-only language model with token embeddings, "
            "sinusoidal positional encoding, causal multi-head attention, "
            "feed-forward networks, and vocabulary projection."
        )
        input_shape = "(batch, sequence)"
        output_shape = "(batch, sequence, vocabulary)"

    st.markdown(f"**Architecture:** {architecture}")
    st.write(description)

    parameter_items = list(model.named_parameters())
    total_parameters = sum(parameter.size for _, parameter in parameter_items)
    total_tensors = len(parameter_items)

    module_records = []

    def inspect_module(module, path=""):
        module_name = path if path else "model"
        direct_parameters = list(module._parameters.items())
        direct_count = sum(
            parameter.size for _, parameter in direct_parameters
        )

        subtree_count = direct_count
        for child_name, child in module._modules.items():
            subtree_count += inspect_module(
                child,
                f"{module_name}.{child_name}",
            )

        module_records.append({
            "name": module_name,
            "type": type(module).__name__,
            "direct_parameters": direct_count,
            "total_parameters": subtree_count,
            "parameter_shapes": [
                (name, tuple(parameter.shape), parameter.size)
                for name, parameter in direct_parameters
            ],
        })
        return subtree_count

    verified_count = inspect_module(model)

    if verified_count != total_parameters:
        st.error("Parameter accounting mismatch detected.")
        return

    module_count = len(module_records)

    st.divider()
    st.subheader("Model statistics")

    first, second, third, fourth = st.columns(4)
    first.metric("Trainable parameters", f"{total_parameters:,}")
    second.metric("Parameter tensors", total_tensors)
    third.metric("Registered modules", module_count)
    fourth.metric("Architecture", "MLP" if architecture == "Regression MLP" else "Transformer")

    left, right = st.columns(2)
    with left:
        st.markdown("**Input shape**")
        st.code(input_shape)
    with right:
        st.markdown("**Output shape**")
        st.code(output_shape)

    # TENSORFORGE_MODEL_ARCHITECTURE_VIZ
    st.divider()
    st.subheader("Visual architecture")

    if architecture == "Regression MLP":
        flow_nodes = [
            ("INPUT", "4 features"),
            ("LINEAR", "4 → 8"),
            ("RELU", "Activation"),
            ("LINEAR", "8 → 3"),
            ("OUTPUT", "3 values"),
        ]
    else:
        flow_nodes = [
            ("TOKENS", "Vocabulary 32"),
            ("EMBEDDING", "16 dimensions"),
            ("POSITION", "Positional encoding"),
            ("DECODER ×2", "4-head attention + feed-forward"),
            ("FINAL NORM", "LayerNorm"),
            ("PROJECTION", "32 logits per token"),
        ]

    flow_cards = [
        f"<div style='flex:1;min-width:125px;padding:14px 10px;"
        f"border:1px solid #34506B;border-radius:11px;"
        f"background:#17243A;text-align:center;'>"
        f"<div style='color:#38BDF8;font-size:11px;font-weight:800;'>"
        f"{label}</div><div style='color:#F1F5F9;font-size:13px;"
        f"margin-top:7px;'>{detail}</div></div>"
        for label, detail in flow_nodes
    ]
    st.markdown(
        "<div style='display:flex;flex-wrap:wrap;align-items:center;"
        "gap:8px;margin:12px 0;'>"
        + "<span style='color:#38BDF8;font-size:18px;'>→</span>".join(
            flow_cards
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Conceptual forward-pass flow. The module hierarchy and parameter "
        "inventory below are inspected from the selected live model."
    )


    st.divider()
    st.subheader("Module hierarchy")

    for record in reversed(module_records):
        depth = record["name"].count(".")
        indent = "　" * depth
        st.markdown(
            f"{indent}- **{record['name']}** "
            f"({record['type']}) — "
            f"{record['total_parameters']:,} parameters"
        )

    st.divider()
    st.subheader("Inspect a module")

    module_names = [record["name"] for record in module_records]
    selected_name = st.selectbox(
        "Choose a module",
        module_names,
        index=0,
    )
    selected = next(
        record for record in module_records
        if record["name"] == selected_name
    )

    detail_a, detail_b, detail_c = st.columns(3)
    detail_a.metric("Module type", selected["type"])
    detail_b.metric(
        "Direct parameters",
        f"{selected['direct_parameters']:,}",
    )
    detail_c.metric(
        "Subtree parameters",
        f"{selected['total_parameters']:,}",
    )

    if selected["parameter_shapes"]:
        lines = []
        for name, shape, count in selected["parameter_shapes"]:
            lines.append(
                f"{name:<18} shape={str(shape):<18} "
                f"parameters={count:,}"
            )
        st.code("\n".join(lines), language="text")
    else:
        st.info("This module has no directly registered parameters.")

    st.divider()
    st.subheader("Complete parameter inventory")

    inventory = []
    for name, parameter in parameter_items:
        inventory.append(
            f"{name:<55} "
            f"shape={str(tuple(parameter.shape)):<18} "
            f"count={parameter.size:,}"
        )

    st.code("\n".join(inventory), language="text")

    st.caption(
        "All counts and shapes above are obtained from TensorForge's "
        "registered Parameter objects. Shared parameters are counted once "
        "by named_parameters()."
    )


def benchmark_page() -> None:
    import platform
    import statistics
    import time

    from tensorforge.nn import ScaledDotProductAttention

    page_header(
        "Benchmark Centre",
        "Measure real TensorForge CPU execution across six framework workloads.",
    )

    st.caption(
        "Measurements use time.perf_counter(). Results are local CPU timings, "
        "not comparisons against other frameworks."
    )

    benchmark_names = [
        "Tensor addition",
        "Matrix multiplication",
        "Autograd backward",
        "Linear forward",
        "Scaled dot-product attention",
        "Transformer forward",
    ]

    selected = st.multiselect(
        "Choose benchmarks",
        benchmark_names,
        default=benchmark_names,
    )

    st.markdown("**Measurement methodology**")
    st.write(
        "2 warm-up runs · 5 measurement rounds · "
        "5 iterations per round (3 for Transformer)"
    )

    if st.button("Run selected benchmarks", type="primary", disabled=not selected):
        rng = np.random.default_rng(42)

        left = Tensor(rng.normal(size=(64, 64)))
        right = Tensor(rng.normal(size=(64, 64)))

        linear = Linear(32, 64)
        linear_input = Tensor(rng.normal(size=(16, 32)))

        attention = ScaledDotProductAttention(causal=True)
        query = Tensor(rng.normal(size=(2, 2, 16, 8)))
        key = Tensor(rng.normal(size=(2, 2, 16, 8)))
        value = Tensor(rng.normal(size=(2, 2, 16, 8)))

        model = TransformerLanguageModel(
            vocab_size=32,
            embedding_dim=16,
            num_heads=2,
            num_layers=1,
            max_length=16,
            feedforward_dim=32,
            seed=42,
        )
        tokens = Tensor(rng.integers(0, 32, size=(2, 16)))

        def backward_pass():
            values = Tensor(
                rng.normal(size=(64, 64)),
                requires_grad=True,
            )
            loss = (values * values).mean()
            loss.backward()

        operations = {
            "Tensor addition": (lambda: left + right, 5),
            "Matrix multiplication": (lambda: left @ right, 5),
            "Autograd backward": (backward_pass, 5),
            "Linear forward": (lambda: linear(linear_input), 5),
            "Scaled dot-product attention": (
                lambda: attention(query, key, value),
                5,
            ),
            "Transformer forward": (lambda: model(tokens), 3),
        }

        results = []

        progress = st.progress(0.0, text="Preparing benchmarks...")
        status = st.empty()

        for index, name in enumerate(selected):
            operation, iterations = operations[name]
            status.write(f"Running: **{name}**")

            for _ in range(2):
                operation()

            measurements = []

            for _ in range(5):
                start = time.perf_counter()

                for _ in range(iterations):
                    operation()

                elapsed = time.perf_counter() - start
                measurements.append(elapsed / iterations * 1000.0)

            results.append({
                "name": name,
                "median": statistics.median(measurements),
                "minimum": min(measurements),
                "iterations": iterations,
            })

            progress.progress(
                (index + 1) / len(selected),
                text=f"Completed {index + 1} of {len(selected)} benchmarks",
            )

        st.session_state["tensorforge_benchmark_results"] = results
        st.session_state["tensorforge_benchmark_environment"] = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        }

        status.success("All selected benchmarks completed.")

    results = st.session_state.get("tensorforge_benchmark_results")
    environment = st.session_state.get("tensorforge_benchmark_environment")

    if results:
        st.divider()
        st.subheader("Measured CPU performance")

        st.caption(
            f"Python {environment['python']} · "
            f"NumPy {environment['numpy']} · "
            f"{environment['platform']}"
        )

        fastest = min(results, key=lambda item: item["median"])
        slowest = max(results, key=lambda item: item["median"])

        metric_columns = st.columns(2)
        metric_columns[0].metric(
            "Benchmarks completed",
            str(len(results)),
        )
        metric_columns[1].metric(
            "Fastest median",
            f"{fastest['median']:.4f} ms",
            fastest["name"],
        )

        st.markdown("**Results**")

        lines = [
            f"{'Operation':<36} {'Median (ms)':>13} {'Minimum (ms)':>14}",
            "-" * 67,
        ]

        for item in results:
            lines.append(
                f"{item['name']:<36} "
                f"{item['median']:>13.4f} "
                f"{item['minimum']:>14.4f}"
            )

        st.code("\n".join(lines))

        st.caption(
            f"Slowest median in this run: {slowest['name']} "
            f"({slowest['median']:.4f} ms). "
            "Timing depends on CPU, system load, Python and NumPy versions."
        )

        st.info(
            "These measurements are a local baseline. They do not establish "
            "performance superiority over PyTorch, TensorFlow, or other frameworks."
        )
    else:
        st.info("Select one or more workloads and run the benchmarks to see measured results.")
def documentation_page() -> None:
    page_header(
        "Technical Overview",
        "Architecture, implementation scope, and project documentation.",
    )

    st.markdown(
        """
        ### Architecture

        1. **Tensor engine** — NumPy-backed tensors and mathematical operations.
        2. **Autograd** — computation graph and reverse-mode differentiation.
        3. **Neural networks** — layers, activations, losses, and model composition.
        4. **Optimizers** — SGD and Adam parameter updates.
        5. **Data pipeline** — datasets and mini-batch data loaders.
        6. **Training engine** — training, validation, and metric histories.
        7. **Transformer** — embeddings, positional encoding, attention,
           normalization, decoder blocks, and language-model output.

        ### Scope and limitations

        TensorForge is an educational, CPU-first framework. It is not a
        replacement for production frameworks and does not claim GPU
        acceleration or production-scale performance.

        ### Project verification

        - 414 automated tests passed in the completed core project.
        - Regression example learns a synthetic linear relationship.
        - Transformer example learns a small synthetic next-token task.
        - CPU benchmarks measure local operation latency.
        """
    )


def main() -> None:
    with st.sidebar:
        st.markdown("## ⚙️ TensorForge")
        st.caption("Interactive framework showcase")
        st.divider()

        page = st.radio(
            "PLAYGROUND",
            [
                "Overview",
                "Tensor Laboratory",
                "Training Laboratory",
                "Model Explorer",
                "Benchmark Centre",
                "Technical Overview",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("TensorForge · v0.1.0")
        st.caption("Built with Python and NumPy")

    pages = {
        "Overview": overview_page,
        "Tensor Laboratory": tensor_lab_page,
        "Training Laboratory": training_page,
        "Model Explorer": model_page,
        "Benchmark Centre": benchmark_page,
        "Technical Overview": documentation_page,
    }
    pages[page]()


if __name__ == "__main__":
    main()