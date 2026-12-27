import os
os.environ["MPLBACKEND"] = "Agg"

import json
import hashlib
import secrets
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import gradio as gr
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ==========================================
# DATASET AND GNN MODEL SETUP
# ==========================================
DATA_FILE = "fraud_sample.csv"
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        "fraud_sample.csv not found. Upload it beside app.py."
    )

df = pd.read_csv(DATA_FILE, on_bad_lines="skip")
df = df.drop_duplicates().reset_index(drop=True)

numeric_cols = df.select_dtypes(include=["number"]).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_original = [
    "Payment Method", "Product Category",
    "Customer Location", "Device Used"
]
for col in categorical_original:
    mode = df[col].mode(dropna=True)
    df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "")

df["Transaction Date"] = pd.to_datetime(
    df["Transaction Date"], errors="coerce"
)
df["Transaction_Day"] = df["Transaction Date"].dt.day
df["Transaction_Month"] = df["Transaction Date"].dt.month
df["Transaction_Weekday"] = df["Transaction Date"].dt.dayofweek

for col in ["Transaction_Day", "Transaction_Month", "Transaction_Weekday"]:
    df[col] = df[col].fillna(df[col].median())

sample_df = df.head(5000).copy().reset_index(drop=True)

# Save category-to-number mappings for new dashboard transactions.
category_maps = {}
for col in categorical_original:
    values = sample_df[col].astype(str).str.strip().str.lower()
    unique_values = sorted(values.unique().tolist())
    category_maps[col] = {value: idx for idx, value in enumerate(unique_values)}
    sample_df[col] = values.map(category_maps[col]).astype(int)

feature_cols = [
    "Transaction Amount", "Quantity", "Customer Age",
    "Account Age Days", "Transaction Hour",
    "Transaction_Day", "Transaction_Month", "Transaction_Weekday",
    "Payment Method", "Product Category",
    "Customer Location", "Device Used"
]
X = sample_df[feature_cols].astype(float)
y = sample_df["Is Fraudulent"].astype(int)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y.to_numpy(), dtype=torch.float32)

# The notebook connects consecutive transactions belonging to the same customer.
G = nx.Graph()
G.add_nodes_from(range(len(sample_df)))
for customer, group in sample_df.groupby("Customer ID"):
    transaction_ids = group.index.tolist()
    for j in range(len(transaction_ids) - 1):
        G.add_edge(transaction_ids[j], transaction_ids[j + 1])

edge_list = list(G.edges())
if edge_list:
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
else:
    edge_index = torch.empty((2, 0), dtype=torch.long)

class FraudGNN(torch.nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.conv1 = GCNConv(input_features, 32)
        self.conv2 = GCNConv(32, 16)
        self.output = torch.nn.Linear(16, 1)

    def forward(self, x, edges):
        x = F.relu(self.conv1(x, edges))
        x = F.relu(self.conv2(x, edges))
        return self.output(x).squeeze(1)

model = FraudGNN(X_tensor.shape[1])
indices = np.arange(len(y_tensor))
try:
    train_idx, _ = train_test_split(
        indices, test_size=0.2, random_state=42,
        stratify=y_tensor.numpy()
    )
except ValueError:
    train_idx = indices

train_idx = torch.tensor(train_idx, dtype=torch.long)
train_labels = y_tensor[train_idx]
positive = train_labels.sum()
negative = len(train_labels) - positive
pos_weight = negative / positive.clamp(min=1)
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

model.train()
for epoch in range(10):
    optimizer.zero_grad()
    logits = model(X_tensor, edge_index)
    loss = criterion(logits[train_idx], y_tensor[train_idx])
    loss.backward()
    optimizer.step()

model.eval()
print("GNN model trained on", len(sample_df), "transactions.")

def predict_fraud(
    customer_id, ip_address, amount, quantity, age, account_days,
    hour, day, month, weekday, payment, category, location, device
):
    raw_categories = {
        "Payment Method": payment,
        "Product Category": category,
        "Customer Location": location,
        "Device Used": device
    }
    encoded = []
    for col in categorical_original:
        value = str(raw_categories[col]).strip().lower()
        encoded.append(category_maps[col].get(value, -1))

    row = np.array([[
        float(amount), float(quantity), float(age), float(account_days),
        float(hour), float(day), float(month), float(weekday),
        *encoded
    ]], dtype=float)
    row_scaled = scaler.transform(row)
    new_x = torch.tensor(row_scaled, dtype=torch.float32)

    # Add the new transaction node and connect it to known transactions
    # for the same customer, matching the notebook's graph construction.
    combined_x = torch.cat([X_tensor, new_x], dim=0)
    new_node = len(sample_df)
    matching_nodes = sample_df.index[
        sample_df["Customer ID"].astype(str).str.strip()
        == str(customer_id).strip()
    ].tolist()

    if matching_nodes:
        add_edges = torch.tensor(
            [[node, new_node] for node in matching_nodes] +
            [[new_node, node] for node in matching_nodes],
            dtype=torch.long
        ).t().contiguous()
        combined_edges = torch.cat([edge_index, add_edges], dim=1)
    else:
        combined_edges = edge_index

    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(combined_x, combined_edges)[new_node]).item()

    percent = score * 100
    result = "Fraudulent Transaction" if score >= 0.5 else "Genuine Transaction"
    if percent >= 70:
        alert = "High Risk - Fraud Alert"
    elif percent >= 40:
        alert = "Medium Risk - Review Required"
    else:
        alert = "Low Risk - Safe"

    return result, f"{percent:.2f}%", alert, "Prediction completed"



# ==========================================
# 1. USER DATABASE
# ==========================================

USER_FILE = "users.json"

def load_users():
    if os.path.exists(USER_FILE):
        try:
            with open(USER_FILE, "r") as f:
                return json.load(f)
        except:
            return {}
    return {}

users = load_users()

def save_users():
    with open(USER_FILE, "w") as f:
        json.dump(users, f)

def make_password(password):
    salt = secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac(
        "sha256", password.encode(),
        bytes.fromhex(salt), 200000
    ).hex()
    return {"salt": salt, "hash": hashed}

def verify_password(password, stored):
    hashed = hashlib.pbkdf2_hmac(
        "sha256", password.encode(),
        bytes.fromhex(stored["salt"]), 200000
    ).hex()
    return secrets.compare_digest(hashed, stored["hash"])


# ==========================================
# 2. REGISTRATION
# ==========================================

def register_user(username, password, confirm):

    username = (username or "").strip().lower()

    if not username or not password or not confirm:
        return "Please fill all fields."

    if len(password) < 8:
        return "Password must contain at least 8 characters."

    if password != confirm:
        return "Passwords do not match."

    if username in users:
        return "Account already exists."

    users[username] = make_password(password)
    save_users()

    return "Account created successfully! Please login."


# ==========================================
# 3. LOGIN
# ==========================================

def login_user(username, password):

    username = (username or "").strip().lower()
    password = password or ""

    if username in users and verify_password(
        password, users[username]
    ):
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            f"### Welcome, {username}!",
            "Login successful!"
        )

    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        "### Welcome!",
        "Invalid username or password."
    )


# ==========================================
# 4. FORGOT PASSWORD
# ==========================================

def forgot_password(username, new_password, confirm_password):

    username = (username or "").strip().lower()
    new_password = new_password or ""
    confirm_password = confirm_password or ""

    if not username:
        return "Enter your username."

    if username not in users:
        return "Account not found."

    if len(new_password) < 8:
        return "Password must contain at least 8 characters."

    if new_password != confirm_password:
        return "Passwords do not match."

    users[username] = make_password(new_password)
    save_users()

    return "Password reset successful! Please login."


# ==========================================
# 5. PASSWORD SHOW / HIDE
# ==========================================

def toggle_password(show):
    return gr.update(type="text" if show else "password")

def toggle_register_password(show):
    kind = "text" if show else "password"
    return gr.update(type=kind), gr.update(type=kind)

def toggle_forgot_password(show):
    kind = "text" if show else "password"
    return gr.update(type=kind), gr.update(type=kind)


# ==========================================
# 6. PAGE NAVIGATION
# ==========================================

def open_register():
    return (
        gr.update(visible=False),
        gr.update(visible=True)
    )

def back_to_login():
    return (
        gr.update(visible=True),
        gr.update(visible=False)
    )

def open_forgot():
    return (
        gr.update(visible=False),
        gr.update(visible=True)
    )

def close_forgot():
    return (
        gr.update(visible=True),
        gr.update(visible=False)
    )

def logout_user():
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        "### Welcome!"
    )


# ==========================================
# 7. IP ADDRESS GRAPH
# ==========================================

def create_ip_graph(ip_address):

    try:
        if "sample_df" not in globals():
            return None, "Dataset not found."

        required = ["IP Address", "Customer ID", "Is Fraudulent"]

        if not all(col in sample_df.columns for col in required):
            return None, "Required dataset columns not found."

        ip_address = str(ip_address).strip()

        matched = sample_df[
            sample_df["IP Address"].astype(str).str.strip()
            == ip_address
        ].head(30)

        if len(matched) == 0:
            return None, "No matching IP connection found."

        graph = nx.Graph()

        for _, row in matched.iterrows():
            customer = str(row["Customer ID"])
            fraud = int(row["Is Fraudulent"])
            graph.add_node(customer, fraud=fraud)

        customers = list(graph.nodes())

        for i in range(len(customers)):
            for j in range(i + 1, len(customers)):
                graph.add_edge(customers[i], customers[j])

        fig, ax = plt.subplots(figsize=(9, 6))

        colors = [
            "red" if graph.nodes[node]["fraud"] == 1
            else "skyblue"
            for node in graph.nodes()
        ]

        nx.draw(
            graph,
            ax=ax,
            with_labels=True,
            node_color=colors,
            node_size=900,
            font_size=7,
            edge_color="gray"
        )

        ax.set_title("IP-Based Transaction Network")
        plt.tight_layout()

        status = (
            f"Matching Transactions: {len(matched)} | "
            f"Nodes: {graph.number_of_nodes()} | "
            f"Edges: {graph.number_of_edges()}"
        )

        return fig, status

    except Exception as e:
        return None, "Graph Error: " + str(e)


# ==========================================
# 8. FRAUD PREDICTION
# ==========================================

def dashboard_prediction(
    customer_id, ip_address,
    amount, quantity, age, account_days,
    hour, day, month, weekday,
    payment, category, location, device
):

    try:
        if not customer_id or not str(customer_id).strip():
            return "Enter Customer ID", "", "", "Not checked", None

        if not ip_address or not str(ip_address).strip():
            return "Enter IP Address", "", "", "Not checked", None

        values = [
            amount, quantity, age, account_days,
            hour, day, month, weekday
        ]

        if any(v is None for v in values):
            return "Fill all numeric fields", "", "", "Not checked", None

        values = [float(v) for v in values]

        if not all(np.isfinite(v) for v in values):
            return "Enter valid numeric values", "", "", "Not checked", None

        (
            amount, quantity, age, account_days,
            hour, day, month, weekday
        ) = values

        if amount < 0 or quantity <= 0 or age <= 0 or account_days < 0:
            return "Invalid transaction details", "", "", "Not checked", None

        if not 0 <= hour <= 23:
            return "Hour must be between 0 and 23", "", "", "Not checked", None

        if not 1 <= day <= 31 or not 1 <= month <= 12:
            return "Invalid transaction date", "", "", "Not checked", None

        if not 0 <= weekday <= 6:
            return "Weekday must be between 0 and 6", "", "", "Not checked", None

        if any(
            not v or not str(v).strip()
            for v in [payment, category, location, device]
        ):
            return "Please complete all fields", "", "", "Not checked", None

        if "sample_df" not in globals():
            raise NameError("Run dataset and graph preparation first.")

        if "predict_fraud" not in globals():
            raise NameError("Run model training first.")

        prediction = predict_fraud(
            customer_id,
            ip_address,
            amount,
            quantity,
            age,
            account_days,
            hour,
            day,
            month,
            weekday,
            payment,
            category,
            location,
            device
        )

        if not isinstance(prediction, (tuple, list)) or len(prediction) != 4:
            raise ValueError("predict_fraud must return 4 values.")

        result, risk, alert, old_connection = prediction

        graph_image, graph_status = create_ip_graph(ip_address)

        return result, risk, alert, graph_status, graph_image

    except Exception as e:
        return (
            "Prediction Error: " + str(e),
            "",
            "",
            "Prediction failed",
            None
        )


# ==========================================
# 9. CSS DESIGN
# ==========================================

custom_css = """

body {
    background: #eef2f7 !important;
}

.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
    font-family: Arial, sans-serif !important;
}

#hero {
    background: linear-gradient(120deg, #101d3a, #123d59, #087e8b);
    padding: 30px;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 20px;
}

#hero h1 {
    color: white !important;
    font-size: 30px;
}

#hero p {
    color: #e1f5f5 !important;
}

#login-card {
    max-width: 520px !important;
    margin: auto !important;
    background: white !important;
    border-radius: 18px !important;
    padding: 25px !important;
    border: 1px solid #dce5ee !important;
}

.panel {
    background: white;
    border-radius: 12px;
    padding: 18px;
    border: 1px solid #dce5ee;
}

button.primary {
    background: linear-gradient(90deg, #087e8b, #123d59) !important;
    color: white !important;
    border-radius: 9px !important;
    font-weight: bold !important;
}

#result {
    border: 2px solid #087e8b;
    border-radius: 12px;
}

#footer {
    text-align: center;
    color: #526579;
    padding: 18px;
}

"""


# ==========================================
# 10. MAIN APPLICATION
# ==========================================

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="blue",
        neutral_hue="slate"
    ),
    css=custom_css,
    title="SecureGuard - Fraud Detection"
) as app:

    # ======================================
    # LOGIN PAGE
    # ======================================

    with gr.Column(visible=True) as login_page:

        gr.HTML("""
        <div id="hero">
            <h1>🛡️ SecureGuard</h1>
            <p>AI POWERED FRAUD DETECTION SYSTEM</p>
            <p>Smart Transaction Analysis | Secure Access</p>
        </div>
        """)

        with gr.Group(elem_id="login-card"):

            gr.Markdown("# Welcome Back!")
            gr.Markdown("Sign in to continue to your account.")

            username = gr.Textbox(
                label="Email or Username",
                placeholder="Enter your username"
            )

            password = gr.Textbox(
                label="Password",
                type="password"
            )

            show = gr.Checkbox(label="Show Password")

            login_btn = gr.Button("Login", variant="primary")

            login_status = gr.Textbox(
                label="Login Status",
                interactive=False
            )

            forgot_btn = gr.Button(
                "Forgot your Password?",
                variant="link",
                size="sm"
            )

            gr.Markdown("---")
            gr.Markdown("<center>Don't have an account yet?</center>")

            create_account_btn = gr.Button(
                "Create an account",
                variant="secondary"
            )

        gr.HTML("""
        <div id="footer">
            Secure Login • Protected Access
        </div>
        """)

    # ======================================
    # FORGOT PASSWORD PAGE
    # ======================================

    with gr.Column(visible=False) as forgot_page:

        with gr.Group(elem_id="login-card"):

            gr.Markdown("## Reset Password")

            gr.Markdown("Enter your username and create a new password.")

            forgot_username = gr.Textbox(
                label="Username",
                placeholder="Enter your registered username"
            )

            reset_password = gr.Textbox(
                label="New Password",
                type="password"
            )

            confirm_reset = gr.Textbox(
                label="Confirm New Password",
                type="password"
            )

            show_forgot = gr.Checkbox(label="Show Passwords")

            reset_btn = gr.Button(
                "Reset Password",
                variant="primary",
                size="sm"
            )

            forgot_status = gr.Textbox(
                label="Status",
                interactive=False
            )

            forgot_back = gr.Button(
                "← Back to Login",
                size="sm"
            )

    # ======================================
    # REGISTRATION PAGE
    # ======================================

    with gr.Column(visible=False) as register_page:

        gr.HTML("""
        <div id="hero">
            <h1>🛡️ SecureGuard</h1>
            <p>CREATE YOUR ACCOUNT</p>
        </div>
        """)

        with gr.Group(elem_id="login-card"):

            gr.Markdown("# Create Account")

            new_username = gr.Textbox(
                label="Email or Username",
                placeholder="Enter your username"
            )

            new_password = gr.Textbox(
                label="Create Password",
                type="password"
            )

            confirm_password = gr.Textbox(
                label="Confirm Password",
                type="password"
            )

            show_register = gr.Checkbox(label="Show Passwords")

            register_btn = gr.Button(
                "Create Account",
                variant="primary"
            )

            register_status = gr.Textbox(
                label="Registration Status",
                interactive=False
            )

            back_btn = gr.Button("← Back to Login")

    # ======================================
    # FRAUD DETECTION DASHBOARD
    # ======================================

    with gr.Column(visible=False) as dashboard_page:

        gr.HTML("""
        <div id="hero">
            <h1>🛡️ E-Commerce Fraud Detection System</h1>
            <p>GNN-Driven Machine Learning Framework</p>
            <p>Smart Transaction Analysis | Fraud Risk Assessment</p>
        </div>
        """)

        with gr.Row():
            welcome = gr.Markdown("### Welcome!")
            logout_btn = gr.Button("Logout", size="lg")

        gr.Markdown("## 📋 Transaction Details")

        with gr.Row():

            with gr.Column(elem_classes="panel"):

                gr.Markdown("### 👤 Customer Information")

                customer_id = gr.Textbox(
                    label="Customer ID",
                    placeholder="Enter Customer ID"
                )

                ip_address = gr.Textbox(
                    label="IP Address",
                    placeholder="Enter IP Address"
                )

                age = gr.Number(label="Customer Age", value=None)

                account_days = gr.Number(
                    label="Account Age Days",
                    value=None
                )

                location = gr.Textbox(
                    label="Customer Location",
                    placeholder="Enter Customer Location"
                )

                device = gr.Dropdown(
                    choices=["Desktop", "Mobile", "Tablet"],
                    label="Device Used",
                    value=None
                )

            with gr.Column(elem_classes="panel"):

                gr.Markdown("### 💳 Transaction Information")

                amount = gr.Number(
                    label="Transaction Amount",
                    value=None
                )

                quantity = gr.Number(
                    label="Quantity",
                    value=None
                )

                payment = gr.Dropdown(
                    choices=[
                        "Credit Card",
                        "Debit Card",
                        "PayPal",
                        "UPI"
                    ],
                    label="Payment Method",
                    value=None
                )

                category = gr.Dropdown(
                    choices=[
                        "Electronics",
                        "Clothing",
                        "Home",
                        "Books"
                    ],
                    label="Product Category",
                    value=None
                )

        gr.Markdown("## 🕒 Transaction Time")

        with gr.Row():

            hour = gr.Number(label="Transaction Hour", value=None)
            day = gr.Number(label="Transaction Day", value=None)
            month = gr.Number(label="Transaction Month", value=None)
            weekday = gr.Number(label="Transaction Weekday", value=None)

        predict_button = gr.Button(
            "🔍 Predict Fraud",
            variant="primary",
            size="lg"
        )

        gr.Markdown("## 📊 Fraud Detection Results")

        with gr.Row():

            result = gr.Textbox(
                label="Prediction Result",
                interactive=False,
                elem_id="result"
            )

            risk = gr.Textbox(
                label="Fraud Risk Score",
                interactive=False
            )

        with gr.Row():

            alert = gr.Textbox(
                label="Risk Alert",
                interactive=False
            )

            connection = gr.Textbox(
                label="Graph Connection Status",
                interactive=False
            )

        gr.Markdown("## 🕸️ Transaction Graph Visualization")

        graph_output = gr.Plot(
            label="IP-Based Transaction Network"
        )

        predict_button.click(
            fn=dashboard_prediction,
            inputs=[
                customer_id,
                ip_address,
                amount,
                quantity,
                age,
                account_days,
                hour,
                day,
                month,
                weekday,
                payment,
                category,
                location,
                device
            ],
            outputs=[
                result,
                risk,
                alert,
                connection,
                graph_output
            ]
        )

        gr.HTML("""
        <div id="footer">
            <p>Artificial Intelligence Project | SVCET</p>
            <p>Academic Year 2026-2027</p>
            <p>GNN-Driven Machine Learning Framework for Fraud Detection</p>
        </div>
        """)

    # ======================================
    # BUTTON EVENTS
    # ======================================

    show.change(
        toggle_password,
        inputs=show,
        outputs=password
    )

    show_register.change(
        toggle_register_password,
        inputs=show_register,
        outputs=[new_password, confirm_password]
    )

    show_forgot.change(
        toggle_forgot_password,
        inputs=show_forgot,
        outputs=[reset_password, confirm_reset]
    )

    login_btn.click(
        login_user,
        inputs=[username, password],
        outputs=[
            login_page,
            register_page,
            forgot_page,
            dashboard_page,
            welcome,
            login_status
        ]
    )

    create_account_btn.click(
        open_register,
        outputs=[login_page, register_page]
    )

    back_btn.click(
        back_to_login,
        outputs=[login_page, register_page]
    )

    forgot_btn.click(
        open_forgot,
        outputs=[login_page, forgot_page]
    )

    forgot_back.click(
        close_forgot,
        outputs=[login_page, forgot_page]
    )

    reset_btn.click(
        forgot_password,
        inputs=[
            forgot_username,
            reset_password,
            confirm_reset
        ],
        outputs=forgot_status
    )

    register_btn.click(
        register_user,
        inputs=[
            new_username,
            new_password,
            confirm_password
        ],
        outputs=register_status
    )

    logout_btn.click(
        logout_user,
        outputs=[
            login_page,
            register_page,
            forgot_page,
            dashboard_page,
            welcome
        ]
    )


# ==========================================
# 11. LAUNCH APPLICATION
# ==========================================

app.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
