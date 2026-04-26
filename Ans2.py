import numpy as np

def load(file):
    data = np.genfromtxt(file, delimiter=',', skip_header=1)
    data = data[~np.isnan(data).any(axis=1)]
    return data[:,:-1], data[:,-1]

def split(X,y):
    idx = np.arange(len(X))
    np.random.shuffle(idx)
    s = int(0.8*len(X))
    return X[idx[:s]], X[idx[s:]], y[idx[:s]], y[idx[s:]]

def knn(Xtr,ytr,Xte,k=3):
    pred=[]
    for x in Xte:
        d=np.sqrt(np.sum((Xtr-x)**2,axis=1))
        ids=np.argsort(d)[:k]
        vals,cnt=np.unique(ytr[ids],return_counts=True)
        pred.append(vals[np.argmax(cnt)])
    return np.array(pred)

def acc(y,p): return np.mean(y==p)

def PCA(X,var):
    m=np.mean(X,axis=0)
    Xc=X-m
    cov=np.dot(Xc.T,Xc)/(len(Xc)-1)

    eigval,eigvec=np.linalg.eig(cov)
    idx=np.argsort(eigval)[::-1]
    eigval,eigvec=eigval[idx],eigvec[:,idx]

    s=0; k=0; tot=np.sum(eigval)
    for i in eigval:
        s+=i; k+=1
        if s/tot>=var: break

    return eigvec[:,:k], m

def transform(X,W,m): return np.dot(X-m,W)

X,y = load("combined_eeg_dataset.csv")

Xtr,Xte,ytr,yte = split(X,y)

# original
p = knn(Xtr,ytr,Xte)
print("Original:", acc(yte,p))

# PCA
W,m = PCA(Xtr,0.99)
Xtr_p, Xte_p = transform(Xtr,W,m), transform(Xte,W,m)

p2 = knn(Xtr_p,ytr,Xte_p)
print("PCA 99%:", acc(yte,p2))
print("Reduced dims:", Xtr_p.shape[1])