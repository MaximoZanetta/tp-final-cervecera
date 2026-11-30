"""Optimización temporal, comparación nivel/cambio y modelo final.
Uso: python src/train_model.py [--registrar] [--version 2.0.0]
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import preprocessing_pipeline as pp

SEMILLA = 42

def candidatos():
    """Búsqueda pequeña, explícita; regularización y complejidad moderadas."""
    for alpha in (1,10,30,100,300):
        yield 'Ridge', {'alpha':alpha}, make_pipeline(StandardScaler(),Ridge(alpha=alpha))
    for alpha in (25,100,300,600):
        yield 'LASSO', {'alpha':alpha}, make_pipeline(StandardScaler(),Lasso(alpha=alpha,max_iter=30000))
    for depth,leaf in ((4,5),(8,5),(None,10)):
        p=dict(n_estimators=250,max_depth=depth,min_samples_leaf=leaf,random_state=SEMILLA,n_jobs=1)
        yield 'Random Forest',p,RandomForestRegressor(**p)
    for depth,n,lr in ((2,200,.05),(3,200,.05),(3,400,.03)):
        p=dict(max_depth=depth,n_estimators=n,learning_rate=lr,subsample=.9,colsample_bytree=.9,reg_lambda=5,random_state=SEMILLA,n_jobs=1,objective='reg:squarederror')
        yield 'XGBoost',p,XGBRegressor(**p)
    for leaves,n,lr in ((7,200,.05),(15,200,.05),(15,400,.03)):
        p=dict(num_leaves=leaves,n_estimators=n,learning_rate=lr,min_child_samples=20,reg_lambda=5,random_state=SEMILLA,n_jobs=1,verbosity=-1)
        yield 'LightGBM',p,LGBMRegressor(**p)


def metricas(y,pred):
    return dict(MAE=float(mean_absolute_error(y,pred)),RMSE=float(np.sqrt(mean_squared_error(y,pred))),R2=float(r2_score(y,pred)))


def registrar_experimentos(tabla, filas, ruta=None, particion="validation_revision"):
    """Agrega registros al esquema histórico, sin sobrescribir experimentos previos."""
    ruta=Path(ruta or pp.RAIZ/'results'/'experiment_logs.csv')
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=pp.RAIZ,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): commit='no_disponible'
    log=tabla.assign(timestamp_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),particion=particion,filas=filas,semilla=SEMILLA,git_commit=commit)
    cols=['timestamp_utc','modelo','particion','filas','MAE','RMSE','R2','hiperparametros','semilla','git_commit']
    ruta.parent.mkdir(parents=True,exist_ok=True)
    existe=ruta.exists() and ruta.stat().st_size>0
    if existe and pd.read_csv(ruta,nrows=0).columns.tolist()!=cols:
        raise ValueError('El log existente tiene un esquema diferente; no se modifica')
    log[cols].to_csv(ruta,mode='a',header=not existe,index=False,lineterminator='\n')


def configuraciones():
    """Misma grilla para nivel y delta, con el nivel actual como offset conocido."""
    for nombre, parametros, modelo in candidatos():
        for objetivo in ('nivel', 'delta'):
            etiqueta = nombre if objetivo == 'nivel' else nombre + ' (delta)'
            yield etiqueta, dict(parametros, objetivo=objetivo), modelo


def ajustar(estimador, parametros, X, y, frio):
    from sklearn.base import clone
    objetivo = y - frio.reindex(y.index) if parametros['objetivo'] == 'delta' else y
    assert objetivo.notna().all()
    return clone(estimador).fit(X.to_numpy(), objetivo.to_numpy())


def predecir(estimador, parametros, X, frio):
    pred = estimador.predict(X.to_numpy())
    return pred + frio.reindex(X.index).to_numpy() if parametros['objetivo'] == 'delta' else pred


def importancia(resultado, repeticiones=15):
    """Permutación de cada feature; el offset Frío D se mantiene observado."""
    X, y = resultado['X_val'], resultado['y_val']
    frio, m, p = resultado['frio_val'], resultado['modelo'], resultado['parametros']
    mae = mean_absolute_error(y, predecir(m,p,X,frio))
    rng = np.random.default_rng(SEMILLA)
    out = {}
    for c in X:
        z = X.copy(); errores = []
        for _ in range(repeticiones):
            z[c] = rng.permutation(X[c].to_numpy())
            errores.append(mean_absolute_error(y,predecir(m,p,z,frio))-mae)
        out[c] = np.mean(errores)
    return pd.Series(out,name='Incremento MAE').sort_values(ascending=False)


def umbral_reemplazo(predicciones, candidato, referencia='Media móvil 7d', bloque=7, n=5000):
    """Bootstrap pareado por bloques calendario. Diferencia positiva favorece candidato.

    El margen de incertidumbre al 95% es un umbral práctico en unidades de MAE,
    no un ahorro de energía. Para reemplazar un modelo desplegado se debe repetir
    el cálculo con las predicciones del incumbente sobre fechas comunes nuevas.
    """
    p = predicciones[['real', referencia, candidato]].dropna().sort_index()
    if not p.index.is_unique or len(p) < 2*bloque:
        raise ValueError('Se requieren fechas únicas y suficientes para bootstrap')
    d = (p.real-p[referencia]).abs() - (p.real-p[candidato]).abs()
    calendario = d.reindex(pd.date_range(d.index.min(),d.index.max(),freq='D')).to_numpy()
    longitud = len(calendario)
    if not 1 <= bloque <= longitud: raise ValueError('Bloque inválido')
    rng = np.random.default_rng(SEMILLA)
    inicios = rng.integers(0,longitud-bloque+1,size=(n,int(np.ceil(longitud/bloque))))
    indices = (inicios[:,:,None]+np.arange(bloque)).reshape(n,-1)[:,:longitud]
    muestras = calendario[indices]
    medias = np.nanmean(muestras,axis=1)
    medias = medias[np.isfinite(medias)]
    mejora = float(d.mean())
    inferior,superior = np.quantile(medias,[.025,.975])
    margen = float(max(0, mejora-inferior, superior-mejora))
    return dict(referencia=referencia,candidato=candidato,n=len(d),bloque_dias=bloque,replicas=len(medias),
                mejora_MAE=mejora,IC95_inferior=float(inferior),IC95_superior=float(superior),
                umbral_MAE=float(np.ceil(margen)),supera_umbral=bool(mejora>np.ceil(margen)))


def optimizar_temporal(out):
    """Selecciona hiperparámetros por CV en Train; compara familias en Validation.

    Se usa el calendario candidato. El detector está fijado por el prefijo hasta
    2022-03-01; los folds empiezan después. Se reajustan preparación y selector
    por fold y se purgan etiquetas D+1 que cruzan el comienzo de comprobación.
    """
    X, y, split = out['X'], out['y'], out['split']
    inicio_val = out['cortes']['inicio_val']
    dias_train = split.index[split.eq('train')]
    dias_val = split.index[split.eq('val')]
    limites = pd.to_datetime(['2022-03-02','2022-06-01','2022-09-01',inicio_val])
    frio = X.frio_kw
    media = frio.reindex(pd.date_range(frio.index.min(),frio.index.max())).rolling(7,min_periods=1).mean()
    configs = list(configuraciones())
    filas, folds = [], []
    from sklearn.base import clone
    for i,(inicio,fin) in enumerate(zip(limites[:-1],limites[1:]),1):
        contexto = X.loc[X.index < inicio]
        idx = dias_train[(dias_train + pd.Timedelta(days=1)) < inicio]
        ev = dias_train[(dias_train >= inicio) & ((dias_train + pd.Timedelta(days=1)) < fin)]
        if not len(ev): raise ValueError('Fold sin observaciones')
        ya = y.reindex(contexto.index).where(contexto.index.isin(idx))
        prep = pp.PreparacionDiaria(**out['linaje']['configuracion']).fit(contexto,ya)
        Z = prep.transform(X.loc[X.index < fin])
        A,B = Z.loc[idx],Z.loc[ev]
        yr,ye = y.loc[idx],y.loc[ev]
        folds.append(dict(fold=i,inicio=str(inicio.date()),fin_exclusivo=str(fin.date()),train=len(idx),evaluacion=len(ev)))
        for nombre,pred in [('Persistencia',frio.loc[ev]),('Media móvil 7d',media.loc[ev])]:
            filas.append(dict(fold=i,id_config=-1,modelo=nombre,hiperparametros='{}',filas=len(ev),**metricas(ye,pred)))
        for j,(nombre,p,estimador) in enumerate(configs):
            m=ajustar(estimador,p,A,yr,frio)
            pred=predecir(m,p,B,frio)
            filas.append(dict(fold=i,id_config=j,modelo=nombre,hiperparametros=json.dumps(p,sort_keys=True),filas=len(ev),**metricas(ye,pred)))
    cv=pd.DataFrame(filas)
    resumen=cv.groupby(['id_config','modelo','hiperparametros'],as_index=False).agg(MAE_CV=('MAE','mean'),desvio_CV=('MAE','std'))
    elegidos=resumen[resumen.id_config.ge(0)].sort_values('MAE_CV',kind='stable').groupby('modelo',sort=False).head(1)
    contexto=X.loc[X.index < inicio_val]
    ya=y.reindex(contexto.index).where(contexto.index.isin(dias_train))
    prep=pp.PreparacionDiaria(**out['linaje']['configuracion']).fit(contexto,ya)
    Z=prep.transform(X.loc[:dias_val.max()]); A,B=Z.loc[dias_train],Z.loc[dias_val]
    yr,ye=y.loc[dias_train],y.loc[dias_val]
    preds=pd.DataFrame({'real':ye,'Persistencia':frio.loc[dias_val],'Media móvil 7d':media.loc[dias_val]})
    val=[]; modelos={}
    for nombre in ['Persistencia','Media móvil 7d']:
        val.append(dict(modelo=nombre,hiperparametros='{}',MAE_CV=float(resumen.loc[resumen.modelo.eq(nombre),'MAE_CV'].iloc[0]),**metricas(ye,preds[nombre])))
    for r in elegidos.itertuples():
        nombre,p,m=configs[r.id_config]; m=ajustar(m,p,A,yr,frio)
        preds[nombre]=predecir(m,p,B,frio); modelos[nombre]=m
        val.append(dict(modelo=nombre,hiperparametros=r.hiperparametros,MAE_CV=r.MAE_CV,**metricas(ye,preds[nombre])))
    val=pd.DataFrame(val).sort_values('MAE',kind='stable'); ganador=val.loc[val.modelo.isin(modelos),'modelo'].iloc[0]
    return dict(cv=cv,resumen=resumen.sort_values('MAE_CV'),folds=pd.DataFrame(folds),validacion=val,predicciones=preds,ganador=ganador,modelo=modelos[ganador],preparacion=prep,X_val=B,y_val=ye,frio_val=frio.loc[dias_val],parametros=json.loads(val.loc[val.modelo.eq(ganador),'hiperparametros'].iloc[0]))


def registrar_busqueda(resultado,ruta=None):
    # Mantiene el esquema histórico; la partición distingue CV de Validation.
    cv=resultado['cv']; val=resultado['validacion']
    for fold,g in cv.groupby('fold'):
        registrar_experimentos(g,int(g.filas.iloc[0]),ruta,particion=f'cv_revision_fold_{fold}')
    registrar_experimentos(val,len(resultado['predicciones']),ruta)


def entrenar_final(out, resultado):
    """Configuración congelada por Validation; reajusta Train+Val y evalúa Test."""
    X,y,split = out['X'],out['y'],out['split']
    inicio = out['cortes']['inicio_test']
    contexto = X.loc[X.index < inicio]
    ajuste = split.index[split.isin(['train','val'])]
    test = split.index[split.eq('test')]
    assert (ajuste+pd.Timedelta(days=1)).max() < inicio
    ya = y.reindex(contexto.index).where(contexto.index.isin(ajuste))
    prep = pp.PreparacionDiaria(**out['linaje']['configuracion']).fit(contexto,ya)
    Z = prep.transform(X)
    nombre, p = resultado['ganador'],resultado['parametros']
    estimador = next(m for n,q,m in configuraciones() if n==nombre and q==p)
    frio = X.frio_kw
    m = ajustar(estimador,p,Z.loc[ajuste],y.loc[ajuste],frio)
    pred = predecir(m,p,Z.loc[test],frio)
    media = frio.reindex(pd.date_range(frio.index.min(),frio.index.max())).rolling(7,min_periods=1).mean()
    preds = pd.DataFrame({'real':y.loc[test],'Persistencia':frio.loc[test],
                          'Media móvil 7d':media.loc[test],nombre:pred})
    tabla = pd.DataFrame([dict(modelo=c,**metricas(preds.real,preds[c])) for c in preds if c!='real'])
    # Se conserva únicamente el contexto necesario para ventanas futuras (30+30 días).
    corte = prep.fin_fit_ - pd.Timedelta(days=60)
    prep.historia_ = prep.historia_.loc[corte:].copy()
    if prep.limpieza_.historia_ is not None:
        prep.limpieza_.historia_ = prep.limpieza_.historia_.loc[corte:].copy()
    Ztest = prep.transform(X.loc[X.index >= inicio])
    np.testing.assert_allclose(predecir(m,p,Ztest.loc[test],frio),pred,rtol=1e-10,atol=1e-8)
    paquete = dict(modelo=m,preparacion=prep,detector=out['detector'],nombre=nombre,
                   parametros=p,features=list(Z.columns),fin_fit=str(prep.fin_fit_.date()),
                   calendario='candidato',recuperar_cierres=True)
    return dict(paquete=paquete,tabla=tabla,predicciones=preds,n_ajuste=len(ajuste),
                rango_ajuste=[str(ajuste.min().date()),str(ajuste.max().date())])


def registrar_modelo(out, resultado, final, version, raiz=None):
    """Guarda nueva versión sin reemplazar v1 ni activar un predictor incompatible."""
    import re, joblib
    raiz = Path(raiz or pp.RAIZ)
    if not re.fullmatch(r'\d+\.\d+\.\d+',version): raise ValueError('Versión X.Y.Z requerida')
    v = 'v'+version
    models = raiz/'models'; models.mkdir(parents=True,exist_ok=True)
    ruta = models/f'modelo_{v}.pkl'; registro = models/'model_registry.json'
    reg = json.loads(registro.read_text(encoding='utf-8')) if registro.exists() else {'latest':None,'models':{}}
    destino = raiz/'data'/'processed'/v
    if v in reg['models'] or ruta.exists() or destino.exists(): raise FileExistsError(f'{v} ya existe; no se sobrescribe')
    linaje = pp.exportar_historico(out['dataset'],out['linaje'],destino)
    joblib.dump(final['paquete'],ruta,compress=3)
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=raiz,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): commit='no_disponible'
    ganador=resultado['ganador']
    val=resultado['validacion'].set_index('modelo').loc[ganador]
    entrada=dict(version=v,modelo=ganador,path=ruta.relative_to(raiz).as_posix(),
        fecha_entrenamiento_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        training_script='src/train_model.py',git_commit=commit,semilla=SEMILLA,
        hiperparametros=resultado['parametros'],metricas_validation={k:float(val[k]) for k in ['MAE','RMSE','R2']},
        metricas_test_interno=final['tabla'].set_index('modelo').to_dict(orient='index'),
        reentrenamiento=dict(particiones=['train','validation'],filas=final['n_ajuste'],rango=final['rango_ajuste']),
        features=final['paquete']['features'],modelo_sha256=pp.calcular_sha256(ruta),
        dataset=(destino/'dataset_final.csv').relative_to(raiz).as_posix(),dataset_sha256=linaje['checksum_dataset'],
        nota_dataset='Exportación sin escalar con preparación Train; el modelo final reajusta selección y preparación en Train+Validation.',
        umbral_reemplazo=umbral_reemplazo(resultado['predicciones'],ganador),
        test_interno_reutilizado=True,test_oculto_utilizado=False,estado='candidato_pendiente_predictor')
    reg['models'][v]=entrada
    # latest continúa señalando a la versión compatible con predict.py actual.
    registro.write_text(json.dumps(reg,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return entrada


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registrar',action='store_true')
    parser.add_argument('--version',help='Entrenar, evaluar y guardar una nueva versión (X.Y.Z)')
    args=parser.parse_args()
    out=pp.run(); r=optimizar_temporal(out)
    print(r['validacion'].to_string(index=False))
    print(umbral_reemplazo(r['predicciones'],r['ganador']))
    if args.registrar or args.version: registrar_busqueda(r)
    if args.version:
        final=entrenar_final(out,r)
        print(final['tabla'].to_string(index=False))
        entrada=registrar_modelo(out,r,final,args.version)
        t=final['tabla'].assign(hiperparametros='{}')
        t.loc[t.modelo.eq(r['ganador']),'hiperparametros']=json.dumps(r['parametros'])
        registrar_experimentos(t,len(final['predicciones']),particion='test_interno_revision')
        print('Registrado como candidato:',entrada['version'])
