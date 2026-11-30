"""Preparación diaria: calidad, características y selección.
El EDA y los experimentos iniciales usan Train histórico. run() prepara el
histórico 70/15/15; --destino exporta sin sustituir los artefactos v1.0.0.
Al final se conservan únicamente las funciones requeridas por predict.py histórico.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from datetime import datetime, timezone

# Rutas del proyecto
RAIZ = Path(__file__).resolve().parent.parent
DATA_DIR = RAIZ / "data"
PROCESSED_DIR = DATA_DIR / "processed"

NOMBRES_ARCHIVOS = [
    "Totalizadores Planta 2020_2022.xlsx",
    "Totalizadores Planta - 2021_2023.xlsx",
    "Totalizadores Planta 2022_2023.xlsx",
]

ARCHIVOS = [
    DATA_DIR / nombre
    for nombre in NOMBRES_ARCHIVOS
]


def calcular_sha256(ruta):
    sha = hashlib.sha256()

    with ruta.open("rb") as f:
        for bloque in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            sha.update(bloque)

    return sha.hexdigest()


def verificar_fuentes():
    ruta_checksums = DATA_DIR / "checksums.json"

    with ruta_checksums.open(
        encoding="utf-8"
    ) as f:
        checksums = json.load(f)

    for archivo in ARCHIVOS:
        clave = f"data/{archivo.name}"

        if not archivo.is_file():
            raise FileNotFoundError(archivo)

        if calcular_sha256(archivo) != checksums[clave]:
            raise ValueError(
                f"Checksum incorrecto: {archivo.name}"
            )

    print("Archivos originales verificados:", len(ARCHIVOS))

def referencias_coherentes(perfiles):
    """Consolida observaciones, sin estimar etiquetas ni ocultar discrepancias."""
    aceptadas, motivos = [], []
    for fecha, grupo in perfiles.groupby('fecha', sort=True):
        buenos = grupo.loc[grupo.valido_completo]
        if grupo.cierre.dropna().nunique() > 1:
            motivo = 'cierres_discrepantes'
        elif buenos.empty:
            motivo = 'sin_perfil_completo_valido'
        elif any(p != buenos.iloc[0].perfil for p in buenos.perfil):
            motivo = 'perfiles_discrepantes'
        else:
            aceptadas.append(buenos.iloc[-1])  # archivos ordenados de antiguo a reciente
            motivo = 'referencia_observada'
        motivos.append((fecha, motivo))
    return pd.DataFrame(aceptadas), pd.DataFrame(motivos, columns=['fecha', 'motivo']).set_index('fecha')


def calibrar_detector(perfiles, fin_calibracion):
    """Umbral a partir de un prefijo cronológico explícito, nunca de Validation/Test."""
    from auxiliar_functions import HORAS, DUR
    corte = pd.Timestamp(fin_calibracion)
    refs, _ = referencias_coherentes(perfiles.loc[
        perfiles.fecha.le(corte) & perfiles.fecha_original.le(corte)])
    if refs.empty:
        raise ValueError('No hay referencias para calibrar el detector')
    matriz = np.array([[p[h] for h in HORAS] for p in refs.perfil])
    p99 = float(np.quantile(np.diff(matriz, axis=1) / np.array(DUR), .99))
    return dict(piso=3*p99, p99=p99, n_calibracion=len(refs), fin_calibracion=str(corte.date()))


def seleccionar_perfiles(perfiles, detector, recuperar_cierres=False):
    """Separa explícitamente medición observada de predictor estimado.

    Solo se recuperan prefijos 00:00–23:00 sin alertas y sin cierres observados
    en ninguna fuente. Los saltos conflictivos se excluyen en esta versión.
    """
    from auxiliar_functions import HORAS, H23, CIERRE, detectar
    refs, control = referencias_coherentes(perfiles)
    seleccion = []
    for r in refs.itertuples():
        v = [r.perfil[h] for h in HORAS]
        alertas, _ = detectar(v, detector['piso'])
        if alertas:
            control.loc[r.fecha, 'motivo'] = 'alerta_salto'
            continue
        seleccion.append(dict(fecha=r.fecha, fecha_original=r.fecha_original,
                              archivo_origen=r.archivo, bloque=r.bloque, perfil=r.perfil,
                              frio_kw=v[-1], frio_observado=v[-1], frio_estimado=0))
    if recuperar_cierres:
        for fecha, grupo in perfiles.groupby('fecha', sort=True):
            if control.loc[fecha, 'motivo'] != 'sin_perfil_completo_valido' or grupo.cierre.notna().any():
                continue
            pref = grupo.loc[grupo.prefijo_valido]
            if pref.empty or any(p != pref.iloc[0].perfil for p in pref.perfil):
                continue
            r = pref.iloc[-1]
            p = dict(r.perfil)
            if detectar([p[h] for h in HORAS[:-1]], detector['piso'])[0]:
                continue
            p[CIERRE] = p[H23] + (p[H23] - p[17*3600])/6*59/60
            seleccion.append(dict(fecha=fecha, fecha_original=r.fecha_original,
                                  archivo_origen=r.archivo, bloque=r.bloque, perfil=p,
                                  frio_kw=p[CIERRE], frio_observado=np.nan, frio_estimado=1))
            control.loc[fecha, 'motivo'] = 'predictor_cierre_estimado'
    if not seleccion:
        raise ValueError('No hay jornadas utilizables')
    seleccion = pd.DataFrame(seleccion).sort_values('fecha').reset_index(drop=True)
    assert seleccion.fecha.is_unique
    return seleccion, control


def objetivo_observado(diario):
    """El target siempre es una lectura observada de la fecha exacta D+1."""
    datos = diario.sort_values('fecha').copy()
    if not datos.fecha.is_unique:
        raise ValueError('Fechas duplicadas')
    datos['fecha_siguiente'] = datos.fecha + pd.Timedelta(days=1)
    datos['target_manana'] = datos.fecha_siguiente.map(datos.set_index('fecha').frio_observado)
    return datos


def preparar_base_diaria(archivos, fin, detector, recuperar_cierres=False, anclas=None, lectura=None, hojas=None):
    """Base diaria sin imputar ni escalar; cutoff obligatorio para ambas fechas.

    Las anclas son candidatas hasta su confirmación. El detector es un parámetro
    externo ya calibrado. No guarda archivos ni actualiza el modelo anterior.
    """
    from auxiliar_functions import leer_bloques_diarios, integrar_cierres_diarios, CIERRE
    archivos = list(map(Path, archivos))
    if pd.Timestamp(detector['fin_calibracion']) > pd.Timestamp(fin):
        raise ValueError('Detector calibrado después del corte de datos')
    perfiles, mapa = lectura if lectura is not None else leer_bloques_diarios(archivos, fin, anclas, hojas=hojas)
    corte = pd.Timestamp(fin)
    assert perfiles.fecha.max() <= corte and perfiles.fecha_original.max() <= corte
    assert mapa.fecha.max() <= corte and mapa.fecha_original.max() <= corte
    seleccion, control = seleccionar_perfiles(perfiles, detector, recuperar_cierres)
    X = integrar_cierres_diarios(archivos, mapa, seleccion, hojas=hojas)
    for k in (3, 6, 12):
        seleccion[f'frio_ultimas_{k}h'] = seleccion.perfil.map(lambda p: p[CIERRE] - p[(24-k)*3600])
    datos = seleccion.drop(columns='perfil').join(X, on='fecha', validate='one_to_one')
    datos = objetivo_observado(datos)
    assert datos.fecha.is_unique
    assert datos.loc[datos.frio_estimado.eq(1), 'frio_observado'].isna().all()
    assert datos.loc[datos.target_manana.notna(), 'fecha_siguiente'].le(corte).all()
    return datos, control


# Transformaciones aprendidas: ruta de revisión, compatible con sklearn Pipeline.
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.impute import KNNImputer

METADATOS_DIARIOS = frozenset(('fecha', 'fecha_original', 'archivo_origen', 'bloque',
                              'frio_observado', 'fecha_siguiente', 'target_manana'))


def separar_predictores_diarios(base):
    """Conserva días sin etiqueta como contexto, nunca incluye target ni metadatos."""
    X = base.drop(columns=list(METADATOS_DIARIOS - {'fecha'}), errors='ignore').set_index('fecha').sort_index()
    X.index = pd.DatetimeIndex(X.index, name='fecha')
    if not X.index.is_unique:
        raise ValueError('Fechas repetidas en predictores')
    return X.apply(pd.to_numeric, errors='raise')


class LimpiezaDiaria(BaseEstimator, TransformerMixin):
    """Filtro, máscara e imputación, ajustados solo con X de entrenamiento.

    Devuelve DataFrame sin escalar. No modifica X ni el target. La mediana
    histórica usa solamente observaciones previas (no valores imputados),
    con fallback en la mediana fija de entrenamiento. En inferencia por lotes,
    se debe incluir el contexto previo disponible; transform no guarda estado.
    """
    def __init__(self, metodo='mediana', extremos='p99', max_faltantes=.5,
                 factor_p99=10., ventana=30, vecinos=5, indicadores=True):
        self.metodo = metodo
        self.extremos = extremos
        self.max_faltantes = max_faltantes
        self.factor_p99 = factor_p99
        self.ventana = ventana
        self.vecinos = vecinos
        self.indicadores = indicadores

    @staticmethod
    def _numerico(X):
        if not isinstance(X, pd.DataFrame) or not isinstance(X.index, pd.DatetimeIndex):
            raise TypeError('Se requiere DataFrame con DatetimeIndex')
        if not X.index.is_unique or X.index.hasnans or not X.columns.is_unique:
            raise ValueError('Fechas o columnas inválidas')
        if METADATOS_DIARIOS.intersection(X.columns):
            raise ValueError('Metadatos o target en predictores')
        return X.apply(pd.to_numeric, errors='raise').astype(float).replace([np.inf,-np.inf],np.nan)

    def _fisico(self, X):
        # Sólo magnitudes eléctricas acumuladas de semántica conocida.
        cols = [c for c in self.no_negativas_ if c in X]
        mask = pd.DataFrame(False, index=X.index, columns=X.columns)
        mask.loc[:, cols] = X[cols].lt(0)
        return X.mask(mask), mask

    def _depurar(self, X):
        X = self._numerico(X).reindex(columns=self.feature_names_in_)
        limpio, fisico = self._fisico(X)
        extremo = limpio.gt(self.umbrales_, axis='columns')
        return limpio.mask(extremo), fisico | extremo

    def fit(self, X, y=None):
        if self.metodo not in ('mediana','historica','knn') or self.extremos not in ('p99','sin_p99'):
            raise ValueError('Método de limpieza desconocido')
        if not 0 <= self.max_faltantes < 1 or self.factor_p99 <= 0 or self.ventana < 1 or self.vecinos < 1:
            raise ValueError('Parámetros de limpieza inválidos')
        X = self._numerico(X).sort_index()
        if X.empty: raise ValueError('Entrenamiento vacío')
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.no_negativas_ = [c for c in X if (c.startswith(('EE | ', 'Energia | ', 'Mycom | '))
                              or c == 'frio_kw' or c.startswith('frio_ultimas_'))
                              and not any(k in c.casefold() for k in ('resto', 'diferencia', 'balance'))]
        limpio, _ = self._fisico(X)
        q99 = limpio.quantile(.99)
        self.umbrales_ = (self.factor_p99*q99).where(q99.gt(0), np.inf) if self.extremos=='p99' else pd.Series(np.inf,index=X.columns)
        depurado, errores = self._depurar(X)
        self.faltantes_train_ = depurado.isna().mean()
        self.n_extremos_train_ = int(errores.sum().sum())
        self.columnas_ = depurado.columns[(self.faltantes_train_ <= self.max_faltantes) & (depurado.nunique() > 1)].tolist()
        self.descartadas_ = [c for c in X if c not in self.columnas_]
        if not self.columnas_: raise ValueError('No quedan predictores variables')
        depurado = depurado[self.columnas_]
        self.medianas_ = depurado.median()
        iqr = depurado.quantile(.75)-depurado.quantile(.25)
        self.escalas_knn_ = iqr.where(iqr.gt(0), depurado.abs().median()).where(lambda s:s.gt(0),1.)
        self.fin_fit_ = X.index.max()
        self.historia_ = depurado.copy() if self.metodo=='historica' else None
        self.knn_ = KNNImputer(n_neighbors=self.vecinos).fit((depurado-self.medianas_)/self.escalas_knn_) if self.metodo=='knn' else None
        # Indicadores fijos para cualquier faltante futuro, incluido uno nunca visto en Train.
        self.nombres_salida_ = self.columnas_ + ([f'{c}__faltante' for c in self.columnas_] if self.indicadores else [])
        return self

    def depurar_sin_imputar(self, X):
        """Aplica máscaras aprendidas conservando las columnas."""
        check_is_fitted(self, 'columnas_')
        return self._depurar(X)[0]

    def diagnostico(self, X):
        check_is_fitted(self, 'columnas_')
        depurado, errores = self._depurar(X)
        return pd.DataFrame({'faltantes_tras_mascara':depurado.isna().sum(), 'valores_enmascarados':errores.sum()})

    def transform(self, X):
        check_is_fitted(self, 'columnas_')
        depurado, _ = self._depurar(X)
        d = depurado[self.columnas_]
        faltantes = d.isna().astype('int8').add_suffix('__faltante')
        if self.metodo == 'mediana':
            salida = d.fillna(self.medianas_)
        elif self.metodo == 'knn':
            if d.empty:
                salida = d.copy()
            else:
                z = self.knn_.transform((d-self.medianas_)/self.escalas_knn_)
                salida = pd.DataFrame(z,index=d.index,columns=d.columns)*self.escalas_knn_+self.medianas_
        else:
            if d.empty: salida = d.copy()
            else:
                h = pd.concat([self.historia_,d]).sort_index(kind='stable')
                h = h.loc[~h.index.duplicated(keep='last')]
                h = h.reindex(pd.date_range(h.index.min(),h.index.max(),name=d.index.name))
                previas = h.shift(1).rolling(self.ventana,min_periods=1).median().reindex(d.index)
                salida = d.fillna(previas).fillna(self.medianas_)
        if self.indicadores: salida = pd.concat([salida,faltantes],axis=1)
        if not np.isfinite(salida.to_numpy()).all(): raise ValueError('La limpieza dejó valores no finitos')
        return salida

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'nombres_salida_')
        return np.asarray(self.nombres_salida_,dtype=object)

# Ingeniería de características de la revisión.
def caracteristicas_diarias(X, insumos=None):
    """Predictores de D para D+1, sin imputar. Incluir historia previa.

    insumos: mismos días, con extremos enmascarados usando el fold de ajuste.
    Ninguna característica consulta observaciones posteriores a D.
    """
    X = LimpiezaDiaria._numerico(X).sort_index()
    Z = X if insumos is None else LimpiezaDiaria._numerico(insumos).reindex(index=X.index, columns=X.columns)
    if X.empty or 'frio_kw' not in X:
        raise ValueError('Se requiere una serie diaria de Frío')
    def col(n):
        return Z[n] if n in Z else pd.Series(np.nan,index=X.index,dtype=float)
    frio = col('frio_kw').where(lambda x:x>=0)
    serie = frio.reindex(pd.date_range(X.index.min(), X.index.max(), name=X.index.name))
    actual = X.reindex(columns=['frio_kw','frio_estimado'])
    temporal = pd.DataFrame(index=X.index)
    for k in (1, 2, 7):
        temporal[f'Lag | Frio D-{k}'] = serie.shift(k).reindex(X.index)
    for k, minimo in ((7,3),(14,7),(30,15)):
        temporal[f'Media | Frio {k}d'] = serie.rolling(k,min_periods=minimo).mean().reindex(X.index)
    temporal['Nivel | Frio menos media 30d'] = frio-temporal['Media | Frio 30d']
    temporal['Nivel | Media 7d menos 30d'] = temporal['Media | Frio 7d']-temporal['Media | Frio 30d']
    manana = X.index + pd.Timedelta(days=1)
    calendario = pd.DataFrame({f'Calendario | dia_{k}':(manana.dayofweek==k).astype(float) for k in range(7)},index=X.index)
    calendario['Calendario | fin_semana'] = (manana.dayofweek>=5).astype(float)
    angulo = 2*np.pi*(manana.month-1)/12
    calendario['Calendario | mes_sin'] = np.sin(angulo)
    calendario['Calendario | mes_cos'] = np.cos(angulo)
    intradia = X.reindex(columns=[f'frio_ultimas_{k}h' for k in (3,6,12)])
    def ratio(a,b):
        return col(a).where(lambda v:v>=0)/col(b).where(lambda v:v>0)
    derivadas = pd.DataFrame(index=X.index)
    for nombre,a,b in [('Frio sobre Servicios','frio_kw','EE | Servicios (Kw)'),
                       ('Aire sobre Servicios','EE | Aire (Kw)','EE | Servicios (Kw)'),
                       ('Envasado sobre Planta','EE | Envasado (Kw)','EE | Planta (Kw)'),
                       ('Frio por Hl Bodega','frio_kw','Produccion | Hl Producido Bodega')]:
        derivadas[f'Ratio | {nombre}'] = ratio(a,b)
    for k in ('EE','Agua','ET','Aire'):
        derivadas[f'Eficiencia | Desviacion {k} Planta (%)'] = 100*(ratio(f'KPI | {k} Planta / Hl',f'KPI | Meta {k} Planta')-1)
    for nombre,a,b in [('Frio x Mycom 7','frio_kw','Mycom | KW Mycom 7'),
                       ('Frio x Produccion Bodega','frio_kw','Produccion | Hl Producido Bodega'),
                       ('Aire x Cerveza Envasada','EE | Aire (Kw)','Produccion | Hl Cerveza Envasada')]:
        derivadas[f'Interaccion | {nombre}'] = col(a).where(lambda v:v>=0)*col(b).where(lambda v:v>=0)
    derivadas = derivadas.replace([np.inf,-np.inf],np.nan)
    grupos = {'frio':actual,'temporal':pd.concat([actual,temporal],axis=1)}
    grupos['calendario'] = pd.concat([grupos['temporal'],calendario],axis=1)
    grupos['intradia'] = pd.concat([grupos['calendario'],intradia],axis=1)
    grupos['derivadas'] = pd.concat([grupos['intradia'],derivadas],axis=1)
    grupos['completo'] = pd.concat([X,temporal,calendario,derivadas],axis=1)
    for g in grupos.values():
        if not g.columns.is_unique: raise ValueError('Característica duplicada')
    return grupos


# Selección supervisada, ajustada exclusivamente en entrenamiento.
class SelectorDiario(BaseEstimator, TransformerMixin):
    """Ranking LASSO escalado o importancia de Random Forest; k es un máximo."""
    def __init__(self, metodo='lasso', k=20, alpha=100., semilla=42):
        self.metodo = metodo
        self.k = k
        self.alpha = alpha
        self.semilla = semilla

    def fit(self, X, y):
        from sklearn.linear_model import Lasso
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler
        X = LimpiezaDiaria._numerico(X)
        if not np.isfinite(X.to_numpy()).all() or not X.index.equals(y.index):
            raise ValueError('Predictores finitos y target alineado requeridos')
        if not np.isfinite(np.asarray(y)).all() or self.k < 1:
            raise ValueError('Target o cantidad de variables inválidos')
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        cols = X.columns[X.nunique() > 1]
        if not len(cols): raise ValueError('No hay predictores variables')
        if self.metodo == 'lasso':
            modelo = Lasso(alpha=self.alpha, max_iter=20000, tol=1e-4).fit(StandardScaler().fit_transform(X[cols]), y)
            importancia = np.abs(modelo.coef_)
        elif self.metodo == 'rf':
            modelo = RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=5,
                        random_state=self.semilla, n_jobs=1).fit(X[cols], y)
            importancia = modelo.feature_importances_
        else:
            raise ValueError('Método de selección desconocido')
        self.importancias_ = pd.Series(importancia,index=cols,name='importancia').sort_values(ascending=False,kind='stable')
        self.columnas_ = self.importancias_.loc[self.importancias_>1e-10].head(self.k).index.tolist()
        if not self.columnas_: raise ValueError('No se encontraron variables con importancia positiva')
        return self

    def transform(self, X):
        check_is_fitted(self, 'columnas_')
        return X.loc[:,self.columnas_].copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self,'columnas_')
        return np.asarray(self.columnas_,dtype=object)



class PreparacionDiaria(BaseEstimator, TransformerMixin):
    """Preparación única de predictores sin escalar, ajustada por fold.

    X contiene todo el contexto diario (incluso días sin etiqueta); y tiene el
    mismo índice y NaN donde no existe cierre observado de D+1. Para pronosticar
    un lote posterior se incluye también el contexto observado después del fit.
    No se aprende nada en transform ni se conservan nuevas filas entre llamadas.
    """
    def __init__(self, grupo='completo', imputacion='historica', selector='lasso', k=20,
                 extremos='p99'):
        self.grupo = grupo
        self.imputacion = imputacion
        self.selector = selector
        self.k = k
        self.extremos = extremos

    def fit(self, X, y):
        X = LimpiezaDiaria._numerico(X).sort_index()
        if not isinstance(y, pd.Series) or not y.index.is_unique or set(y.index) != set(X.index):
            raise ValueError('y debe estar alineado con todo el contexto, incluidos NaN')
        y = y.reindex(X.index)
        if np.isinf(y.to_numpy(dtype=float)).any() or not y.notna().any():
            raise ValueError('Etiquetas inválidas')
        self.historia_ = X.copy()
        self.fin_fit_ = X.index.max()
        self.mascara_ = LimpiezaDiaria(extremos=self.extremos).fit(X)
        G = caracteristicas_diarias(X, self.mascara_.depurar_sin_imputar(X))[self.grupo]
        self.limpieza_ = LimpiezaDiaria(metodo=self.imputacion, extremos=self.extremos).fit(G)
        Z = self.limpieza_.transform(G)
        self.selector_ = None if self.selector == 'sin_seleccion' else SelectorDiario(metodo=self.selector,k=self.k).fit(Z.loc[y.notna()],y.dropna())
        self.columnas_ = list(Z.columns if self.selector_ is None else self.selector_.get_feature_names_out())
        return self

    def transform(self, X):
        check_is_fitted(self, 'columnas_')
        X = LimpiezaDiaria._numerico(X).reindex(columns=self.historia_.columns)
        if X.empty:
            return pd.DataFrame(index=X.index,columns=self.columnas_,dtype=float)
        h = pd.concat([self.historia_,X]).sort_index(kind='stable')
        h = h.loc[~h.index.duplicated(keep='last')]
        # Las ventanas se calculan sobre contexto, no solo sobre pares etiquetados.
        G = caracteristicas_diarias(h,self.mascara_.depurar_sin_imputar(h))[self.grupo]
        Z = self.limpieza_.transform(G).loc[X.index]
        return Z.loc[:,self.columnas_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self,'columnas_')
        return np.asarray(self.columnas_,dtype=object)


def exportar_revision_train(base, preparacion, destino, detector, fuentes):
    """Exportación provisional de Train, sin escalar, fuera de los entregables v1.

    No exporta Test ni Validation; el directorio debe ser nuevo o vacío.
    El manifiesto propio usa rutas relativas al directorio de exportación.
    """
    destino = Path(destino).resolve()
    if destino == PROCESSED_DIR.resolve() or (destino.exists() and any(destino.iterdir())):
        raise ValueError('Usar un directorio nuevo/vacío, distinto de data/processed')
    X = separar_predictores_diarios(base)
    y = base.set_index('fecha').target_manana.reindex(X.index)
    if X.index.max() > pd.Timestamp('2022-11-12') or (y.dropna().index+pd.Timedelta(days=1)).max() > pd.Timestamp('2022-11-12'):
        raise ValueError('Exportación de revisión limitada al Train histórico')
    if preparacion.fin_fit_ != X.index.max():
        raise ValueError('La preparación no corresponde al corte de exportación')
    Z = preparacion.transform(X).loc[y.notna()]
    salida = Z.assign(target_manana=y.dropna(), split='train').reset_index()
    assert salida.fecha.is_unique and not salida.isna().any().any()
    destino.mkdir(parents=True,exist_ok=True)
    csv = destino/'dataset_final.csv'
    salida.to_csv(csv,index=False,lineterminator='\n',date_format='%Y-%m-%d',float_format='%.17g')
    hashes = {csv.name:calcular_sha256(csv)}
    linaje = {
        'estado':'provisional_train_historico', 'fecha_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'script':'src/preprocessing_pipeline.py','script_sha256':calcular_sha256(Path(__file__)),
        'auxiliar_sha256':calcular_sha256(Path(__file__).with_name('auxiliar_functions.py')),
        'fuentes':{Path(p).name:calcular_sha256(Path(p)) for p in fuentes},
        'fechas_absolutas_certificadas':False,'test_evaluado':False,
        'corte_train':str(X.index.max().date()),'detector':detector,
        'transformaciones':['Segmentar en orden de filas y asignar calendario candidato','Consolidar perfiles observados coherentes; excluir alertas','Extrapolar solo predictores con prefijo válido','Integrar siete hojas y normalizar Vapor L5','Construir target observado de D+1','Ajustar máscaras P99, características causales, limpieza y selector exclusivamente sobre Train'],
        'configuracion':preparacion.get_params(), 'variables':list(Z.columns),
        'columnas_descartadas':preparacion.limpieza_.descartadas_,
        'shapes':{'X_train':list(Z.shape),'X_val':None,'X_test':None},
        'n_contexto':len(X),'n_etiquetas_estimadas':0,'escalado':False,
        'checksum_dataset':hashes[csv.name],
        'nota':'No sustituye dataset oficial. Reajustar transformadores y selector en cada fold desde la base diaria, no desde este CSV.'}
    (destino/'data_lineage.json').write_text(json.dumps(linaje,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x: x.item())+'\n',encoding='utf-8')
    (destino/'checksums.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
    return salida,linaje


def particionar_diario(base):
    """70/15/15 cronológico por fecha D; purga pares que cruzan los cortes."""
    X = separar_predictores_diarios(base)
    y = base.set_index('fecha').target_manana.reindex(X.index)
    dias = y.dropna().index
    i, j = round(.70*len(dias)), round(.85*len(dias))
    if not 0 < i < j < len(dias):
        raise ValueError('No hay datos suficientes para tres particiones')
    v, t = dias[i], dias[j]
    split = pd.Series('test', index=dias, name='split')
    split.loc[dias < t] = 'val'
    split.loc[dias < v] = 'train'
    cruza = ((dias < v) & (dias+pd.Timedelta(days=1) >= v)) | ((dias < t) & (dias+pd.Timedelta(days=1) >= t))
    split = split.loc[~cruza]
    return X, y, split, dict(inicio_val=v, inicio_test=t, purgados=int(cruza.sum()))


def exportar_historico(dataset, linaje, destino):
    """Exporta sin escalar a un directorio vacío; no cambia los artefactos previos."""
    destino = Path(destino).resolve()
    if destino == PROCESSED_DIR.resolve() or (destino.exists() and any(destino.iterdir())):
        raise ValueError('Usar un directorio nuevo/vacío, distinto de data/processed')
    destino.mkdir(parents=True, exist_ok=True)
    csv = destino/'dataset_final.csv'
    dataset.to_csv(csv,index=False,lineterminator='\n',date_format='%Y-%m-%d',float_format='%.17g')
    linaje = dict(linaje, checksum_dataset=calcular_sha256(csv))
    (destino/'data_lineage.json').write_text(json.dumps(linaje,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item())+'\n',encoding='utf-8')
    (destino/'checksums.json').write_text(json.dumps({csv.name:linaje['checksum_dataset']},indent=2)+'\n',encoding='utf-8')
    return linaje


def run(destino=None, configuracion=None, fin='2023-10-26'):
    """Prepara el histórico; ajuste solo en Train. No evalúa modelos ni Test."""
    from auxiliar_functions import leer_bloques_diarios
    verificar_fuentes()
    lectura = leer_bloques_diarios(ARCHIVOS, fin)
    detector = calibrar_detector(lectura[0], '2022-03-01')
    base, control = preparar_base_diaria(ARCHIVOS, fin, detector,
                                         recuperar_cierres=True, lectura=lectura)
    X, y, split, cortes = particionar_diario(base)
    A = X.loc[X.index < cortes['inicio_val']]
    ya = y.reindex(A.index).where(A.index.isin(split.index[split.eq('train')]))
    prep = PreparacionDiaria(**(configuracion or {})).fit(A, ya)
    Z = prep.transform(X).loc[split.index]
    dataset = Z.assign(target_manana=y.reindex(Z.index), split=split).reset_index()
    assert dataset.fecha.is_unique and np.isfinite(Z.to_numpy()).all()
    linaje = dict(estado='historico_70_15_15', fecha_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        script='src/preprocessing_pipeline.py', script_sha256=calcular_sha256(Path(__file__)),
        fuentes={p.name:calcular_sha256(p) for p in ARCHIVOS},
        fechas_absolutas_certificadas=False, test_interno_reutilizado=True, test_oculto_utilizado=False,
        nota_calendario='Calendario consecutivo candidato; excepción agosto 2023 no certificada. No se modifican etiquetas para optimizar MAE.',
        detector=detector, configuracion=prep.get_params(), variables=list(Z.columns),
        cortes={k:str(v.date()) if isinstance(v,pd.Timestamp) else int(v) for k,v in cortes.items()},
        shapes={k:[int(split.eq(k).sum()),Z.shape[1]] for k in ('train','val','test')},
        rangos={k:[str(split.index[split.eq(k)].min().date()),str(split.index[split.eq(k)].max().date())] for k in ('train','val','test')},
        pasos=['Segmentación y consolidación','Control físico y detector fijo calibrado en Train','Cierres estimados solo para predictores','Integración y alias','Target observado D+1','Partición cronológica y purga','Ajuste de limpieza, ingeniería y selección en Train'],
        escalado=False, nota='Para CV usar base diaria y reajustar por fold; no usar CSV seleccionado previamente.')
    if destino is not None:
        linaje=exportar_historico(dataset,linaje,destino)
    return dict(base=base, control=control, perfiles=lectura[0], mapa=lectura[1], detector=detector,
                preparacion=prep, dataset=dataset, linaje=linaje, X=X, y=y, split=split, cortes=cortes)


def main_revision():
    import argparse
    parser = argparse.ArgumentParser(description='Preparación del histórico 70/15/15')
    parser.add_argument('--destino', type=Path, help='Directorio nuevo o vacío, fuera de data/processed')
    args = parser.parse_args()
    out = run(destino=args.destino)
    print('Shapes:',out['linaje']['shapes'],'| destino:', args.destino or 'memoria')

# Compatibilidad temporal con predict.py v1.0.0.
COLUMNAS_HISTORICAS = ['frio_lag_1d', 'frio_lag_7d', 'frio_media_3d', 'frio_media_7d']

def normalizar_horas(horas):
    """Corrige únicamente los desfases exactos de un segundo."""
    esperadas = pd.TimedeltaIndex([pd.Timedelta(hours=h) for h in range(24)] + [pd.Timedelta(hours=23, minutes=59)])
    segundo = pd.Timedelta(seconds=1)
    return horas.where(~(horas - segundo).isin(esperadas), horas - segundo)

def limpiar_temporal(ee_raw):
    """
    Excluye registros sin fecha u hora y normaliza
    desfases exactos de un segundo.
    """
    ee = ee_raw.dropna(subset=['fecha', 'hora']).copy()
    registros_excluidos = len(ee_raw) - len(ee)
    ee['hora_original'] = ee['hora']
    ee['hora_normalizada'] = normalizar_horas(ee['hora_original'])
    desfase = ee['hora_original'].ne(ee['hora_normalizada'])
    claves_originales = ['archivo_origen', 'fecha', 'hora_original']
    claves_normalizadas = ['archivo_origen', 'fecha', 'hora_normalizada']
    duplicados_antes = ee.duplicated(claves_originales).sum()
    duplicados_despues = ee.duplicated(claves_normalizadas).sum()
    print('\nLIMPIEZA TEMPORAL')
    print('Registros excluidos:', registros_excluidos)
    print('Registros conservados:', len(ee))
    print('Horarios normalizados:', int(desfase.sum()))
    print('Duplicados nuevos:', int(duplicados_despues - duplicados_antes))
    assert ee['fecha'].notna().all()
    assert ee['hora_normalizada'].notna().all()
    assert len(ee) + registros_excluidos == len(ee_raw)
    return ee

def seleccionar_jornadas_temporales(ee_trabajo):
    """
    Excluye fechas con jornadas apiladas y conserva
    días con 25 horarios y cierre numérico.
    """
    claves = ['archivo_origen', 'fecha']
    conteo = ee_trabajo.groupby(claves).size().reset_index(name='registros')
    fechas_apiladas = conteo.loc[conteo['registros'] > 25, claves]
    fechas_ambiguas = set(fechas_apiladas['fecha'])
    apilados = ee_trabajo.merge(fechas_apiladas, on=claves, how='inner').sort_values(claves + ['fila_excel']).copy()
    apilados['bloque'] = apilados['hora_normalizada'].eq(pd.Timedelta(0)).groupby([apilados['archivo_origen'], apilados['fecha']]).cumsum()
    total_bloques = apilados.groupby(claves + ['bloque']).ngroups
    ee_sin_apilados = ee_trabajo.loc[~ee_trabajo['fecha'].isin(fechas_ambiguas)].copy()
    horarios_validos = {pd.Timedelta(hours=h) for h in range(24)}
    cierre = pd.Timedelta(hours=23, minutes=59)
    horarios_validos.add(cierre)
    control_temporal = ee_sin_apilados.groupby(claves).agg(n_registros=('hora_normalizada', 'size'), n_horas=('hora_normalizada', 'nunique'), esquema_correcto=('hora_normalizada', lambda s: set(s) == horarios_validos)).reset_index()
    control_temporal['valida'] = (control_temporal['n_registros'] == 25) & (control_temporal['n_horas'] == 25) & control_temporal['esquema_correcto']
    jornadas_validas = control_temporal.loc[control_temporal['valida'], claves]
    ee_temporal = ee_sin_apilados.merge(jornadas_validas, on=claves, how='inner', validate='many_to_one')
    cierres = ee_temporal.loc[ee_temporal['hora_normalizada'] == cierre, claves + ['frio_kw']].dropna(subset=['frio_kw'])
    ee_temporal = ee_temporal.merge(cierres[claves], on=claves, how='inner', validate='many_to_one')
    print('\nCONTROL DE JORNADAS')
    print('Combinaciones archivo-fecha apiladas:', len(fechas_apiladas))
    print('Fechas ambiguas:', len(fechas_ambiguas))
    print('Bloques apilados identificados:', total_bloques)
    print('Jornadas completas con cierre numérico:', len(cierres))
    print('Fechas distintas conservadas:', ee_temporal['fecha'].nunique())
    print('Registros horarios:', len(ee_temporal))
    assert len(ee_temporal) == len(cierres) * 25
    assert not cierres.duplicated(claves).any()
    return ee_temporal

def evaluar_calidad_frio(ee_temporal):
    """Evalúa las seis reglas de calidad sin exigir tamaños históricos."""
    claves = ['archivo_origen', 'fecha']
    datos = ee_temporal.sort_values(claves + ['hora_normalizada']).copy()
    datos['variacion'] = datos.groupby(claves)['frio_kw'].diff()
    calidad = datos.groupby(claves).agg(lecturas_nulas=('frio_kw', lambda s: s.isna().sum()), descensos=('variacion', lambda s: (s < 0).sum()), negativos=('frio_kw', lambda s: (s < 0).sum()), maximo=('frio_kw', 'max'))
    inicio = pd.Timedelta(0)
    cierre = pd.Timedelta(hours=23, minutes=59)
    calidad['inicio'] = datos.loc[datos['hora_normalizada'] == inicio].set_index(claves)['frio_kw']
    calidad['cierre'] = datos.loc[datos['hora_normalizada'] == cierre].set_index(claves)['frio_kw']
    calidad['reinicio_incorrecto'] = calidad['inicio'].ne(0)
    calidad['tiene_descensos'] = calidad['descensos'] > 0
    calidad['valor_extremo'] = calidad['maximo'] > 1000000
    calidad['cierre_invalido'] = calidad['cierre'].isna() | (calidad['cierre'] <= 0)
    calidad['tiene_negativos'] = calidad['negativos'] > 0
    calidad['tiene_nulos'] = calidad['lecturas_nulas'] > 0
    controles = ['reinicio_incorrecto', 'tiene_descensos', 'valor_extremo', 'cierre_invalido', 'tiene_negativos', 'tiene_nulos']
    calidad['apta_calidad'] = ~calidad[controles].any(axis=1)
    return (calidad, controles)

def aplicar_umbrales_extremos(X, umbrales):
    """Aplica límites superiores aprendidos en Train, sin reajustarlos."""
    umbrales = pd.Series(umbrales, dtype=float).reindex(X.columns)
    mascara = X.gt(umbrales, axis='columns')
    return (X.mask(mascara), mascara)

def aplicar_imputacion_industrial(X, medianas, columnas_indicadores=()):
    """Imputa con medianas de Train y conserva indicadores previos a imputar."""
    columnas_indicadores = list(columnas_indicadores)
    resultado = X.fillna(pd.Series(medianas, dtype=float)).copy()
    indicadores = X[columnas_indicadores].isna().astype(int)
    indicadores.columns = [f'{c} | faltante' for c in columnas_indicadores]
    return pd.concat([resultado, indicadores], axis=1)

def agregar_calendario(X, fechas):
    """
    Incorpora cinco características temporales:
    mes, día de semana, fin de semana y
    codificación cíclica anual.
    """
    resultado = X.copy()
    fechas = pd.to_datetime(fechas)
    resultado['mes'] = fechas.dt.month.to_numpy()
    resultado['dia_semana'] = fechas.dt.day_of_week.to_numpy()
    resultado['fin_semana'] = (fechas.dt.day_of_week >= 5).astype(int).to_numpy()
    dias_del_anio = np.where(fechas.dt.is_leap_year, 366, 365)
    angulo = 2 * np.pi * (fechas.dt.day_of_year.to_numpy() - 1) / dias_del_anio
    resultado['sen_anual'] = np.sin(angulo)
    resultado['cos_anual'] = np.cos(angulo)
    return resultado

def calcular_historicas(frio_diario):
    """Calcula los lags y medias usando días calendario estrictamente previos."""
    serie_frio = frio_diario.set_index('fecha')['frio_kw'].sort_index().asfreq('D')
    historicas = pd.DataFrame(index=serie_frio.index)
    historicas['frio_lag_1d'] = serie_frio.shift(1)
    historicas['frio_lag_7d'] = serie_frio.shift(7)
    historicas['frio_media_3d'] = serie_frio.shift(1).rolling(3, min_periods=3).mean()
    historicas['frio_media_7d'] = serie_frio.shift(1).rolling(7, min_periods=7).mean()
    historicas = historicas.reset_index()
    return historicas

def incorporar_historicas(X, fechas, historicas):
    """Alinea las características históricas por fecha, sin usar D+1."""
    valores = fechas.to_frame(name='fecha').merge(historicas, on='fecha', how='left', validate='one_to_one')
    resultado = X.copy()
    for columna in COLUMNAS_HISTORICAS:
        resultado[columna] = valores[columna].to_numpy()
    return resultado

def aplicar_imputacion_historica(X, medianas_historicas, columnas=None):
    """Imputa cada variable histórica y crea su indicador de faltante."""
    columnas = COLUMNAS_HISTORICAS if columnas is None else columnas
    resultado = X.copy()
    for columna in columnas:
        resultado[f'{columna} | faltante'] = X[columna].isna().astype(int)
        resultado[columna] = X[columna].fillna(medianas_historicas[columna])
    return resultado

def calcular_ratios_industriales(X, nombres=None):
    """
    Construye cuatro ratios industriales a partir
    de variables base previamente depuradas.

    Si falta algún componente, el ratio queda en NaN.
    No permite denominadores nulos o negativos.
    """
    formulas = {'Ratio | Frio sobre Servicios': ('frio_kw', 'EE | Servicios (Kw)'), 'Ratio | Aire sobre Servicios': ('EE | Aire (Kw)', 'EE | Servicios (Kw)'), 'Ratio | Envasado sobre Planta': ('EE | Envasado (Kw)', 'EE | Planta (Kw)'), 'Ratio | Frio por Hl Bodega': ('frio_kw', 'Produccion | Hl Producido Bodega')}
    if nombres is not None:
        formulas = {nombre: formulas[nombre] for nombre in nombres}
    ratios = pd.DataFrame(index=X.index)
    for nombre, (numerador_col, denominador_col) in formulas.items():
        numerador = pd.to_numeric(X[numerador_col], errors='coerce')
        denominador = pd.to_numeric(X[denominador_col], errors='coerce')
        numerador = numerador.where(numerador >= 0)
        denominador = denominador.where(denominador > 0)
        ratio = numerador / denominador
        ratios[nombre] = ratio.replace([np.inf, -np.inf], np.nan)
    return ratios

def limpiar_valores_derivados(X, nuevas_features):
    """Aplica las reglas de validez de eficiencia, ratios e interacciones."""
    columnas_eficiencia = [c for c in nuevas_features if c.startswith('Eficiencia | ')]
    columnas_ratios_interacciones = [c for c in nuevas_features if c.startswith(('Ratio | ', 'Interaccion | '))]
    resultado = X.copy()
    resultado[nuevas_features] = resultado[nuevas_features].replace([np.inf, -np.inf], np.nan)
    for columna in columnas_eficiencia:
        resultado[columna] = resultado[columna].mask(resultado[columna] < -100)
    for columna in columnas_ratios_interacciones:
        resultado[columna] = resultado[columna].mask(resultado[columna] < 0)
    return resultado

def aplicar_imputacion_derivada(X, nuevas_features, medianas, indicadores):
    """Crea indicadores antes de imputar con los parámetros de Train."""
    resultado = X.copy()
    for columna in indicadores:
        resultado[f'{columna} | faltante'] = resultado[columna].isna().astype(int)
    resultado[nuevas_features] = resultado[nuevas_features].fillna(pd.Series(medianas, dtype=float))
    return resultado

def aplicar_transformacion_derivada(X, nuevas_features, medianas_derivadas, umbrales_derivadas, indicadores_derivadas):
    """Aplica limpieza, umbrales e imputación aprendidos con Train."""
    resultado = limpiar_valores_derivados(X, nuevas_features)
    resultado[nuevas_features], _ = aplicar_umbrales_extremos(resultado[nuevas_features], umbrales_derivadas)
    return aplicar_imputacion_derivada(resultado, nuevas_features, medianas_derivadas, indicadores_derivadas)

# Contrato de inferencia: dependencias de las características efectivamente elegidas.
def columnas_requeridas(preparacion):
    from auxiliar_functions import HOJAS
    dependencias = {
        'Ratio | Frio sobre Servicios': ['EE | Servicios (Kw)'],
        'Ratio | Aire sobre Servicios': ['EE | Aire (Kw)', 'EE | Servicios (Kw)'],
        'Ratio | Envasado sobre Planta': ['EE | Envasado (Kw)', 'EE | Planta (Kw)'],
        'Ratio | Frio por Hl Bodega': ['Produccion | Hl Producido Bodega'],
        'Interaccion | Frio x Mycom 7': ['Mycom | KW Mycom 7'],
        'Interaccion | Frio x Produccion Bodega': ['Produccion | Hl Producido Bodega'],
        'Interaccion | Aire x Cerveza Envasada': ['EE | Aire (Kw)', 'Produccion | Hl Cerveza Envasada'],
    }
    for k in ('EE', 'Agua', 'ET', 'Aire'):
        dependencias[f'Eficiencia | Desviacion {k} Planta (%)'] = [f'KPI | {k} Planta / Hl', f'KPI | Meta {k} Planta']
    raw = set(preparacion.historia_.columns)
    insumos = set()
    for c in preparacion.get_feature_names_out():
        c = str(c).removesuffix('__faltante')
        if c in raw:
            insumos.add(c)
        elif c in dependencias:
            insumos.update(dependencias[c])
        elif not c.startswith(('Lag | Frio ', 'Media | Frio ', 'Nivel | ', 'Calendario | ')):
            raise ValueError(f'Dependencia no reconocida: {c}')
    requeridas = {'Consolidado EE': {'DIA', 'HORA', 'Frio (Kw)'}}
    hojas = {v:k for k,v in HOJAS.items()}
    hojas['Energia'] = 'Totalizadores Energia'
    for c in sorted(insumos):
        if c in {'frio_kw', 'frio_estimado'} or c.startswith('frio_ultimas_'):
            continue
        pref, separador, nombre = c.partition(' | ')
        if not separador or pref not in hojas:
            raise ValueError(f'No se reconoce la columna original de {c}')
        requeridas.setdefault(hojas[pref], {'DIA','HORA'}).add(nombre)
    return requeridas


def validar_archivos_prediccion(archivos, requeridas):
    """Contrato por nombres; para un lote de fuentes, las columnas industriales
    deben existir en al menos una fuente (como en la consolidación histórica).
    Cada fuente requiere las hojas y cabeceras temporales utilizadas.
    """
    from auxiliar_functions import metadatos_excel, cabeceras_fila
    import zipfile
    from lxml import etree as ET
    cobertura = {h:set() for h in requeridas}
    for archivo in map(Path, archivos):
        if not archivo.is_file(): raise FileNotFoundError(f'No existe el Excel: {archivo}')
        if archivo.suffix.lower() not in ('.xlsx','.xlsm'):
            raise ValueError(f'Formato Excel no admitido: {archivo.name}')
        with zipfile.ZipFile(archivo) as z:
            ss, rutas = metadatos_excel(z)
            faltan = set(requeridas)-rutas.keys()
            if faltan: raise ValueError(f'{archivo.name}: faltan hojas {sorted(faltan)}')
            for hoja in requeridas:
                with z.open(rutas[hoja]) as f:
                    fila = next(ET.iterparse(f, events=('end',), tag='{*}row'), None)
                    cols = set(cabeceras_fila(fila[1],ss)) if fila is not None else set()
                esenciales = {'DIA','HORA'} | ({'Frio (Kw)'} if hoja=='Consolidado EE' else set())
                if esenciales-cols:
                    raise ValueError(f'{archivo.name}, hoja {hoja}: faltan columnas {sorted(esenciales-cols)}')
                if 'Vapor _Vapor_L5 (KG)' in cols: cols.add('Vapor_L5 (KG)')
                cobertura[hoja].update(cols)
    for hoja, cols in requeridas.items():
        faltan=cols-cobertura[hoja]
        if faltan: raise ValueError(f'Hoja {hoja}: faltan columnas necesarias {sorted(faltan)}')


def preparar_prediccion(archivos, paquete, fin=None):
    """Misma base y transformadores de entrenamiento, sin fit en inferencia."""
    archivos = [Path(archivos)] if isinstance(archivos,(str,Path)) else list(map(Path,archivos))
    if not archivos: raise ValueError('Indicar al menos un Excel')
    if len({p.name for p in archivos}) != len(archivos): raise ValueError('Los Excel deben tener nombres distintos')
    preparacion = paquete['preparacion']
    requeridas = columnas_requeridas(preparacion)
    validar_archivos_prediccion(archivos,requeridas)
    base, control = preparar_base_diaria(archivos, fin or '2262-04-11', paquete['detector'],
                        recuperar_cierres=paquete['recuperar_cierres'], hojas=requeridas)
    X = separar_predictores_diarios(base)
    Z = preparacion.transform(X)
    if list(Z.columns)!=list(paquete['features']) or not np.isfinite(Z.to_numpy()).all():
        raise ValueError('Características incompatibles con el modelo registrado')
    return Z, X.frio_kw, base, control


if __name__ == "__main__":
    main_revision()
