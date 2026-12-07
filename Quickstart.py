from probly.method import dropout
from probly.representer import representer
from probly.quantification import quantify
from probly.evaluation.ood import evaluate_ood
from sklearn.datasets import make_moons
import torch
from torch import nn
#net = ...  # get neural network
X, y = make_moons(n_samples=500, noise=0.05, random_state=0)
data_id = torch.from_numpy(X).float()
labels = torch.from_numpy(y).long()
data_ood = torch.rand(500, 2) * 4 + 4

net = nn.Sequential(
    nn.Linear(2, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 2),
)
# transform model: keep dropout active at inference (MC dropout)
model = dropout(net, p=0.25, predictor_type="logit_classifier")

#train(model)  # train model as usual
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
model.train()
for _ in range(300):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(data_id), labels)
    loss.backward()
    opt.step()
model.eval()

# represent uncertainty: turn stochastic forward passes into a predictive distribution
rep = representer(model, num_samples=50)
out_id = rep.represent(data_id)
out_ood = rep.represent(data_ood)

# quantify epistemic (model) uncertainty
eu_id = quantify(out_id).epistemic.detach().numpy()
eu_ood = quantify(out_ood).epistemic.detach().numpy()

# evaluate: does uncertainty separate in-distribution from out-of-distribution?
print(evaluate_ood(eu_id, eu_ood))