import tempfile
from pathlib import Path
import numpy as np
import letters_lab5 as lab


def main():
    audit=lab.gradient_audit()
    assert audit['passed'],audit
    p=lab.softmax(np.array([[10000.,10001.,9999.],[-10000.,-10001.,-9999.]]))
    np.testing.assert_allclose(p.sum(axis=1),1)
    assert np.isfinite(p).all()
    # Проверка всей цепочки на разных искусственных бинарных векторах.
    rng=np.random.default_rng(2027)
    proto=rng.integers(0,2,(3,35))
    samples=[];labels=[]
    for c in range(3):
        for n in range(10):
            v=proto[c].copy();idx=rng.choice(35,3,replace=False);v[idx]=1-v[idx]
            samples.append(v);labels.append(c)
    X=np.array(samples,float);y=np.array(labels)
    mask=np.tile(np.arange(10)<7,3)
    for h in (2,3,6):
        net,r=lab.train(X[mask],y[mask],h,1)
        assert r['converged'],r
        assert sum(a.size for a in net.values())==39*h+3
        e=lab.evaluate(net,X[~mask],y[~mask])
        assert np.array(e['confusion']).sum()==9
        assert 0<=e['accuracy']<=1
    for m in range(11):
        v,idx=lab.corrupt(X[0],m,rng)
        assert np.sum(v!=X[0])==m and len(set(idx.tolist()))==m
    # Проверка отклонения неверного ввода и разделения строго по номеру.
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'fixture.txt'
        chunks=[]
        for c in range(3):
            for n in range(10):
                chunks.append(f'CLASS {c+1} SAMPLE {n+1}\n'+lab.grid_text(X[c*10+n]))
        f.write_text('\n\n'.join(reversed(chunks)),encoding='utf-8')
        xr,yr,ids=lab.read_dataset(f)
        np.testing.assert_array_equal(xr,X);np.testing.assert_array_equal(yr,y)
        assert sum(n<=7 for _,n in ids)==21
        f.write_text('CLASS 1 SAMPLE 1\n?????\n',encoding='utf-8')
        try:lab.read_dataset(f)
        except ValueError:pass
        else:raise AssertionError('Принят неверный ввод')
        # Полный путь: 15 обучений, шум, интерпретация, шесть графиков и JSON.
        f.write_text('; ИСКУССТВЕННЫЙ ТЕХНИЧЕСКИЙ ТЕСТ\n'+'\n\n'.join(chunks),encoding='utf-8')
        peer_chunks=[v for i,v in enumerate(chunks) if i%10 in (0,1)]
        (Path(tmp)/'peer.txt').write_text('\n\n'.join(peer_chunks),encoding='utf-8')
        (Path(tmp)/'unknown.txt').write_text('CLASS 0 SAMPLE 1\n'+lab.grid_text(np.zeros(35)),encoding='utf-8')
        original_root=lab.ROOT
        lab.ROOT=Path(tmp)
        try:
            result=lab.run_all(f,Path(tmp)/'synthetic_validation')
        finally:
            lab.ROOT=original_root
        assert len(result['runs'])==15
        assert len(result['figures'])==6
        assert len(result['demonstrations'])==11
        assert result['missing']==[]
        assert len(result['peer']['pred'])==6
        assert result['unknown']['rejected_would_be_correct']==0
    # При уверенности ниже порога все три объекта отклоняются.
    zero={k:np.zeros_like(v) for k,v in lab.init_net(3,1).items()}
    e=lab.evaluate(zero,X[:3],np.array([0,1,2]))
    assert e['rejected']==3 and e['rejected_would_be_correct']==1
    noise=lab.noise_test(zero,X[~mask],y[~mask])
    assert len(noise['rows'])==11 and noise['first_below_80']==0
    print('Проверки пройдены: градиенты всех 120 параметров, устойчивый softmax, обучение,')
    print('размеры и число параметров, метрики, чтение и валидация, шум и порог отказа.')
    print('Входы искусственные. Эти проверки НЕ являются результатами персональной лабораторной.')
    print('Максимальное расхождение градиентов:',audit['max_abs'])


if __name__=='__main__':main()
