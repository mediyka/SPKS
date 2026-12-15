"""ЛР № 3. Запуск: python analyze_community.py."""
from collections import Counter, defaultdict
from datetime import datetime
from itertools import product
from math import exp, sqrt
from pathlib import Path
import json
import re
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))

net = read('network.json')
previous = read('lr2_results.json')
features = {row['id']: row for row in read('features.json')}
scores = {int(key): val for key,val in read('post_scores.json').items()}
seed = previous['seed']
posts = defaultdict(list)
for row in net['posts']:
    posts[row['author']].append(row)
start, end = [datetime.fromisoformat(net[k]) for k in ('time_start','time_end')]
peak = start + (end-start)/2
decay = .35
min_weight = exp(-decay*2)
min_similarity = .20

# У дружбы нет даты. Время ближайшего к пику комментария пары служит прокси.
interactions = defaultdict(list)
for e in net['interactions']:
    stamp = datetime.fromisoformat(e['time'])
    if start <= stamp < end:
        interactions[tuple(sorted((e['actor'],e['target_author'])))].append(e)
friend = nx.DiGraph()
friend.add_nodes_from(features)
friend.add_edges_from(net['friend_arcs'])
near = set(nx.single_source_shortest_path_length(friend,seed,cutoff=2))
F = nx.DiGraph()
F.add_nodes_from(sorted(near))
friend_weights = []
for u,v in sorted(friend.subgraph(near).edges()):
    events = interactions[tuple(sorted((u,v)))]
    delta = min((abs((datetime.fromisoformat(e['time'])-peak).total_seconds())/86400
                 for e in events),default=float('inf'))
    weight = exp(-decay*delta)
    friend_weights.append(dict(u=u,v=v,weight=weight,retained=weight+1e-12>=min_weight))
    if weight+1e-12>=min_weight:
        F.add_edge(u,v,weight=weight)
scc = sorted((sorted(c) for c in nx.strongly_connected_components(F)),key=lambda c:(-len(c),c))
component = next(c for c in scc if seed in c)
isolates = sorted(nx.isolates(F))
def eligible(u):
    return features[u]['profile'] and features[u]['streak']>=7
# В методичке для структурной ветки используется строгий порог >25%.
def relevant(p):
    result = scores[p['id']]
    return result['score']>=25 and result['rule']
structural = {u for u in component if u!=seed and eligible(u) and
              any(relevant(p) and scores[p['id']]['score']>25 for p in posts[u])}

contacts = {v if u==seed else u for u,v in interactions if seed in (u,v)}
stop = set('а без бы был была были было в во вот вы да для до его ее за и из или их к как ко кто ли мы на над не него нет ни но ну о об оно от по под при про с со так там то у уже что чтобы это эта эти этот я ты он она они очень просто теперь мой всю мне'.split())
def profile(u):
    words = Counter()
    for p in posts[u]:
        for token in re.findall(r'[^\W_]+',p['text'].lower().replace('ё','е')):
            if token not in stop and not token.isdigit():
                words[token]+=1
    return dict(sorted(words.items(),key=lambda item:(-item[1],item[0]))[:20])
profiles = {u:profile(u) for u in sorted(contacts|{seed})}
def cosine(a,b):
    norm=sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
    return sum(v*b.get(t,0) for t,v in a.items())/norm if norm else 0
similarities = {u:cosine(profiles[seed],profiles[u]) for u in sorted(contacts)}
above = {u for u in contacts if similarities[u]>=min_similarity}
semantic = {u for u in above if eligible(u)}
common = structural & semantic
union = structural | semantic

# Индекс для всех найденных агентов и точки входа.
members = union | {seed}
G = nx.Graph()
G.add_nodes_from(sorted(members))
reaction_counts = Counter()
for (u,v),events in sorted(interactions.items()):
    if u in members and v in members:
        G.add_edge(u,v)
        for e in events:
            reaction_counts[e['target_author']]+=1
degree = nx.degree_centrality(G)
between = nx.betweenness_centrality(G,normalized=True)
max_reactions = max(reaction_counts.values(),default=1)
vectors = {u:[degree[u],between[u],sum(relevant(p) for p in posts[u])/len(posts[u]),
              reaction_counts[u]/max_reactions] for u in sorted(members)}
weights = [.3,.2,.3,.2]
def indices(ws):
    return {u:sum(w*x for w,x in zip(ws,vec))/sum(ws) for u,vec in vectors.items()}
index = indices(weights)
ordered = sorted(index.values())
q = .75*(len(ordered)-1)
lo = int(q)
cut = ordered[lo]+(q-lo)*(ordered[min(lo+1,len(ordered)-1)]-ordered[lo])
core = sorted(u for u,value in index.items() if value>=cut)
def ranks(vals):
    arr=sorted(vals,key=vals.get)
    result={}
    i=0
    while i<len(arr):
        j=i+1
        while j<len(arr) and abs(vals[arr[j]]-vals[arr[i]])<1e-12:
            j+=1
        for u in arr[i:j]:
            result[u]=(i+j+1)/2
        i=j
    return result
def spearman(a,b):
    aa,bb=ranks(a),ranks(b)
    center=(len(aa)+1)/2
    x=[aa[u]-center for u in a]
    y=[bb[u]-center for u in a]
    den=sqrt(sum(v*v for v in x)*sum(v*v for v in y))
    return max(-1,min(1,sum(i*j for i,j in zip(x,y))/den)) if den else None
scenarios = [{'scales':scale,'rho':spearman(index,indices([a*b for a,b in zip(weights,scale)]))}
             for scale in product([.8,1,1.2],repeat=4)]
rhos=[case['rho'] for case in scenarios if case['rho'] is not None]

def metrics(tp,fp,fn):
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
# Для методики согласия «соответствует критериям» задаётся независимо от обеих веток.
baseline = {u for u in features if u!=seed and eligible(u) and any(relevant(p) for p in posts[u])}
missed = baseline-union
agreement = metrics(len(common),len(structural^semantic),len(missed))
truth = set(read('ground_truth.json'))-{seed}
quality = {name:metrics(len(group&truth),len(group-truth),len(truth-group))
           for name,group in [('structural',structural),('semantic',semantic),('common',common),('union',union)]}
result = dict(seed=seed,peak=peak.isoformat(),decay=decay,min_weight=min_weight,min_similarity=min_similarity,
              friends=list(sorted(near)),friend_weights=friend_weights,scc=scc,isolates=isolates,
              component=component,contacts=sorted(contacts),similarity=similarities,
              similarity_pass=sorted(above),profiles=profiles,structural=sorted(structural),
              semantic=sorted(semantic),common=sorted(common),union=sorted(union),
              structural_only=sorted(structural-semantic),semantic_only=sorted(semantic-structural),
              agreement_missed=sorted(missed),agreement=agreement,quality=quality,
              vectors=vectors,index=index,cut=cut,core=core,weights=weights,
              rho_mean=sum(rhos)/len(rhos) if rhos else None,rho_min=min(rhos,default=None),scenarios=scenarios)
(ROOT/'lr3_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
pos = ({seed:(-.65,0), next(u for u in F if u!=seed):(.65,0)}
       if len(F)==2 else nx.spring_layout(F,seed=42,weight='weight'))
colors=['#e59b20' if u==seed else '#127663' if u in structural else '#a7b6c8' for u in F]
nx.draw_networkx_nodes(F,pos,node_color=colors,node_size=1500 if len(F)==2 else 385,ax=ax)
nx.draw_networkx_labels(F,pos,font_size=12 if len(F)==2 else 7,ax=ax)
nx.draw_networkx_edges(F,pos,arrows=True,arrowsize=18,node_size=1500 if len(F)==2 else 385,
    edge_color='#557088',width=[.5+F[u][v]['weight'] for u,v in F.edges()],ax=ax,
    connectionstyle='arc3,rad=0.25' if len(F)==2 else 'arc3')
if len(F)==2:
    ax.set_xlim(-1.1,1.1)
    ax.set_ylim(-.45,.45)
    ax.set_title('Взаимная дружба   ·   вес каждой дуги '+str(round(next(iter(F.edges(data='weight')))[2],3)).replace('.',','))
ax.set_axis_off()
fig.savefig(ROOT/'friends_graph.png',dpi=180)
plt.close(fig)

fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
order=sorted(index,key=lambda u:(-index[u],u))
ax.bar([str(u) for u in order],[index[u] for u in order],
       color=['#127663' if u in core else '#a7b6c8' for u in order])
ax.axhline(cut,ls='--',color='#a05c16',label=f'75-й перцентиль: {cut:.3f}')
ax.set(xlabel='ID агента',ylabel='Индекс I',ylim=(0,1))
ax.legend()
fig.savefig(ROOT/'index_chart.png',dpi=180)
print('Первый агент:',seed,'; структурный:',sorted(structural),'; семантический:',sorted(semantic),
      '; пересечение:',sorted(common),'; ядро:',core)
