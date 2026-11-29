import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

COMMON_ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53]
HYB_TYPES = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

def _rich_atom_features(atom):
    z = atom.GetAtomicNum()
    atom_oh = [int(z == a) for a in COMMON_ATOMS] + [int(z not in COMMON_ATOMS)]
    deg_oh = [int(min(atom.GetTotalDegree(), 5) == d) for d in range(6)]
    hyb = atom.GetHybridization()
    hyb_oh = [int(hyb == h) for h in HYB_TYPES] + [int(hyb not in HYB_TYPES)]
    hs_oh = [int(min(atom.GetTotalNumHs(includeNeighbors=True), 4) == h) for h in range(5)]
    misc = [
        atom.GetFormalCharge() / 2.0,
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED),
        z / 100.0,
    ]
    return atom_oh + deg_oh + hyb_oh + hs_oh + misc

def _smiles_to_graph(smiles, device):
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
    x = torch.tensor([_rich_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32, device=device)
    edges = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges.extend([[i, j], [j, i]])
    edge_index = (
        torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()
        if edges else torch.empty((2, 0), dtype=torch.long, device=device)
    )
    batch_idx = torch.zeros(x.size(0), dtype=torch.long, device=device)
    return x, edge_index, batch_idx, 1

class BatchedGCNBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.res = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x, edge_index):
        num_nodes = x.size(0)
        if edge_index.numel() == 0:
            agg = x
        else:
            loops = torch.arange(num_nodes, device=x.device).unsqueeze(0).repeat(2, 1)
            ei = torch.cat([edge_index, loops], dim=1)
            deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
            deg.index_add_(0, ei[0], torch.ones(ei.size(1), device=x.device, dtype=x.dtype))
            deg_inv_sqrt = torch.pow(deg.clamp(min=1.0), -0.5)
            norm = deg_inv_sqrt[ei[0]] * deg_inv_sqrt[ei[1]]
            agg = torch.zeros_like(x)
            agg.index_add_(0, ei[1], x[ei[0]] * norm.unsqueeze(-1))
        return F.gelu(self.norm(self.linear(agg) + self.res(x)))

class BatchedMolecularEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=128):
        super().__init__()
        self.gcn1 = BatchedGCNBlock(in_dim, hidden_dim)
        self.gcn2 = BatchedGCNBlock(hidden_dim, hidden_dim)
        self.gcn3 = BatchedGCNBlock(hidden_dim, hidden_dim)

    def forward(self, x, edge_index, batch_idx, batch_size):
        h = self.gcn1(x, edge_index)
        h = self.gcn2(h, edge_index)
        h = self.gcn3(h, edge_index)
        dim = h.size(1)
        idx = batch_idx.unsqueeze(-1).expand(-1, dim)
        mean_pool = torch.zeros((batch_size, dim), device=h.device, dtype=h.dtype)
        mean_pool.scatter_add_(0, idx, h)
        counts = torch.bincount(batch_idx, minlength=batch_size).clamp(min=1).unsqueeze(-1).to(h.dtype)
        mean_pool = mean_pool / counts
        max_pool = torch.full((batch_size, dim), -1e9, device=h.device, dtype=h.dtype)
        max_pool.index_reduce_(0, batch_idx, h, reduce="amax", include_self=True)
        return torch.cat([mean_pool, max_pool], dim=-1)

class HighAccuracyDDIClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, num_classes=86):
        super().__init__()
        self.encoder = BatchedMolecularEncoder(in_dim, hidden_dim)
        mol_dim = hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(mol_dim * 4, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, num_classes),
        )

    def forward(self, g1, g2):
        h1 = self.encoder(*g1)
        h2 = self.encoder(*g2)
        pair_vec = torch.cat([h1, h2, torch.abs(h1 - h2), h1 * h2], dim=-1)
        return self.classifier(pair_vec)

class DDIPredictor:
    def __init__(self, checkpoint_path="ddi_deployment_model.pt", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.label_offset = ckpt["label_offset"]
        self.id_to_description = ckpt["id_to_description"]
        self.drug_id_to_smiles = ckpt["drug_id_to_smiles"]

        self.model = HighAccuracyDDIClassifier(
            in_dim=ckpt["in_feats"],
            hidden_dim=ckpt["hidden_dim"],
            num_classes=ckpt["num_classes"],
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def resolve_smiles(self, drug_input):
        key = drug_input.strip().upper()
        if key in self.drug_id_to_smiles:
            return self.drug_id_to_smiles[key]
        return drug_input.strip()

    def predict(self, drug_1, drug_2, top_k=3):
        s1 = self.resolve_smiles(drug_1)
        s2 = self.resolve_smiles(drug_2)
        g1 = _smiles_to_graph(s1, self.device)
        g2 = _smiles_to_graph(s2, self.device)

        with torch.no_grad():
            probs = F.softmax(self.model(g1, g2), dim=-1).squeeze(0)
            top_probs, top_indices = torch.topk(probs, k=min(top_k, probs.size(0)))

        results = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            desc = self.id_to_description.get(idx, "Unknown interaction")
            desc_formatted = desc.replace("#Drug1", drug_1).replace("#Drug2", drug_2)
            results.append({
                "interaction_type_id": idx + self.label_offset,
                "confidence_percent": round(prob * 100, 2),
                "description": desc_formatted,
            })
        return {
            "drug_1": drug_1,
            "drug_2": drug_2,
            "smiles_1": s1,
            "smiles_2": s2,
            "top_prediction": results[0],
            "top_k_predictions": results,
        }
