"""Predicción diaria D -> D+1 con el paquete versionado de v2.0.0.
Uso: python src/predict.py archivo.xlsx --version 2.0.0 [--evaluar]
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import preprocessing_pipeline as pp

REGISTRO = pp.RAIZ / 'models' / 'model_registry.json'


def load_model(version='latest'):
    reg = json.loads(REGISTRO.read_text(encoding='utf-8'))
    versiones = reg['models']
    v = reg.get('latest') if version == 'latest' else 'v'+version.removeprefix('v')
    if v not in versiones:
        raise ValueError(f'Versión {v} no registrada. Disponibles: {sorted(versiones)}')
    info = versiones[v]
    ruta = pp.RAIZ / info['path']
    if not ruta.is_file(): raise FileNotFoundError(f'Falta el modelo: {ruta}')
    if pp.calcular_sha256(ruta) != info['modelo_sha256']:
        raise ValueError(f'Hash SHA-256 incorrecto para {v}')
    paquete = joblib.load(ruta)  # cargar únicamente artefactos propios confiables
    if not isinstance(paquete, dict) or not {'modelo','preparacion','detector','features','parametros','recuperar_cierres'} <= paquete.keys():
        raise ValueError(f'{v} pertenece al predictor anterior. Usar --version 2.0.0 o recuperar el código de esa versión desde Git.')
    if list(paquete['features']) != info['features']:
        raise ValueError('Características del paquete y registry no coinciden')
    if list(paquete['preparacion'].get_feature_names_out()) != info['features']:
        raise ValueError('El transformador no coincide con el registry')
    return paquete, v


def load_and_preprocess(filepath, version='latest', *, paquete=None, fin=None, detalles=False):
    if paquete is None: paquete, _ = load_model(version)
    datos = pp.preparar_prediccion(filepath, paquete, fin=fin)
    return datos if detalles else (datos[0], datos[0].index)


def predict_consumption(filepath, version='latest', *, evaluar=True, desde=None, hasta=None, fin=None):
    paquete, v = load_model(version)
    Z, frio, base, control = load_and_preprocess(filepath, paquete=paquete, fin=fin, detalles=True)
    pred = np.asarray(paquete['modelo'].predict(Z.to_numpy()),dtype=float)
    if paquete['parametros']['objetivo']=='delta': pred += frio.reindex(Z.index).to_numpy()
    if pred.shape != (len(Z),) or not np.isfinite(pred).all():
        raise ValueError('Predicciones no finitas o dimensiones incorrectas')
    salida = pd.DataFrame({'fecha':Z.index, 'prediccion_frio_kw':pred})
    if desde: salida = salida.loc[salida.fecha.ge(pd.Timestamp(desde))]
    if hasta: salida = salida.loc[salida.fecha.le(pd.Timestamp(hasta))]
    if salida.empty or not salida.fecha.is_unique: raise ValueError('No hay fechas válidas y únicas en el intervalo')
    salida = salida.sort_values('fecha').reset_index(drop=True)
    print(f'Modelo: {v} | Variables: {Z.shape[1]} | Predicciones: {len(salida)}')
    print(f'Período D: {salida.fecha.min().date()} a {salida.fecha.max().date()}')
    print('Control de jornadas:', control.motivo.value_counts().to_dict())
    desplazadas = int(base.fecha.ne(base.fecha_original).sum())
    if desplazadas:
        print(f'AVISO: {desplazadas} fechas candidatas difieren de su etiqueta original; calendario no certificado.')
    if evaluar:
        real = salida.fecha.map(base.set_index('fecha').target_manana)
        ok = real.notna()
        if ok.any():
            mae = float(np.abs(real.loc[ok]-salida.loc[ok,'prediccion_frio_kw']).mean())
            print(f'MAE: {mae:.2f} | Pares con D+1 observado: {int(ok.sum())}/{len(salida)}')
        else: print('MAE no disponible: no hay cierres observados D+1 para comparar.')
    return salida


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archivos',nargs='+',type=Path,help='Excel nuevo; varios solo para consolidar histórico')
    ap.add_argument('--version',default='latest')
    ap.add_argument('--output','--salida',dest='salida',type=Path,default=Path('results/predicciones.csv'))
    evaluacion=ap.add_mutually_exclusive_group()
    evaluacion.add_argument('--evaluar',dest='evaluar',action='store_true',help='Informar MAE con los cierres D+1 observados (por defecto)')
    evaluacion.add_argument('--sin-evaluar',dest='evaluar',action='store_false',help='Generar únicamente predicciones')
    ap.set_defaults(evaluar=True)
    ap.add_argument('--desde',help='Fecha D inicial de salida (AAAA-MM-DD)')
    ap.add_argument('--hasta',help='Fecha D final de salida (AAAA-MM-DD)')
    ap.add_argument('--corte-lectura',help='Corte de lectura para reproducir el histórico')
    args=ap.parse_args(argv)
    try:
        salida=predict_consumption(args.archivos,args.version,evaluar=args.evaluar,
                    desde=args.desde,hasta=args.hasta,fin=args.corte_lectura)
        ruta=pp.RAIZ/args.salida
        ruta.parent.mkdir(parents=True,exist_ok=True)
        salida.to_csv(ruta,index=False,encoding='utf-8',date_format='%Y-%m-%d',lineterminator='\n')
        print('Predicciones generadas en:',ruta)
    except (ValueError,KeyError,OSError,TypeError,zipfile.BadZipFile) as e:
        print(f'ERROR: {e}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
