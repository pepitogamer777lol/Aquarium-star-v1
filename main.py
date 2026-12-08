import json
import os
import re
import time
from typing import Literal, Optional

from fastapi import FastAPI, Header, HTTPException, status
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from supabase import Client, create_client

# ==========================================
# CONFIGURACIÓN DE ENTORNO
# ==========================================
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_SERVICE_KEY = os.environ["SUPABASE_SERVICE_KEY"]
NOMBRE_API = os.environ.get("API_BRAND_NAME", "RobloxForge Luau API")
MODELO_LLM = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MODELO_EMBEDDING = os.environ.get("GEMINI_EMBED_MODEL", "text-embedding-004")

client_genai = genai.Client(api_key=GEMINI_API_KEY)
supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

app = FastAPI(
    title=NOMBRE_API,
    version="1.0.0",
    description="API especializada en generación y arquitectura de código Luau para Roblox.",
)

# ==========================================
# SYSTEM INSTRUCTION ULTRA ESPECIALIZADO
# ==========================================
SYSTEM_INSTRUCTION_LUAU = """
Eres un ingeniero senior especializado EXCLUSIVAMENTE en Luau para Roblox Studio.
Tu objetivo es producir código Luau limpio, seguro, modular, mantenible y listo para producción.

REGLAS OBLIGATORIAS DE LUAU Y ROBLOX:
1. Encabezado y tipado:
   - Usa `--!strict` cuando el código sea tipado o modular; evita errores de tipos en Luau.
   - Define `export type` o tipos claros en `ModuleScript` y funciones complejas.
2. Servicios y referencias:
   - Usa SIEMPRE `game:GetService("NombreServicio")` (ej. `Players`, `ReplicatedStorage`, `RunService`, `TweenService`, `UserInputService`, `DataStoreService`, `MarketplaceService`).
   - Usa `WaitForChild` con precaución y timeouts o referencias claras cuando exista riesgo de condiciones de carrera.
3. Concurrencia y tiempos:
   - Usa `task.wait()`, `task.spawn()`, `task.delay()` y `task.defer()`.
   - PROHIBIDO usar `wait()`, `spawn()` o `delay()` legacy.
4. Seguridad Cliente-Servidor (FilteringEnabled):
   - Nunca confíes en datos enviados por el cliente (`LocalScript`) hacia el servidor (`Script`) vía `RemoteEvent` o `RemoteFunction`.
   - Valida tipo, rango, cooldowns y permisos en el servidor antes de aplicar cambios o recompensas.
5. Limpieza y memoria:
   - Desconecta o agrupa conexiones (`RBXScriptConnection`) y evita fugas de memoria en bucles o spawns frecuentes.
6. APIs obsoletas:
   - Evita APIs deprecadas como `BodyVelocity`, `BodyPosition`, `CollectionService:GetCollection` antigua o patrones legacy sin `task`.
7. Salida:
   - Devuelve ÚNICAMENTE un objeto JSON válido que cumpla el esquema solicitado, sin bloques markdown adicionales ni texto fuera del JSON.
"""

# ==========================================
# ESQUEMAS DE ENTRADA Y SALIDA
# ==========================================
TipoScriptRoblox = Literal["Script", "LocalScript", "ModuleScript"]


class PeticionGenerarLuau(BaseModel):
    prompt: str = Field(..., min_length=3, description="Qué sistema o mecánica de Roblox quieres crear.")
    script_tipo: TipoScriptRoblox = Field(default="Script", description="Tipo de script de Roblox.")
    ubicacion_sugerida: str = Field(default="ServerScriptService", description="Dónde ubicarlo en el Explorer.")
    usar_ejemplos_db: bool = Field(default=True, description="Buscar ejemplos similares en Supabase.")
    limite_ejemplos: int = Field(default=3, ge=1, le=6)


class RespuestaEstructuradaLuau(BaseModel):
    titulo: str
    script_tipo: TipoScriptRoblox
    ubicacion_sugerida: str
    codigo_luau: str
    explicacion_tecnica: str
    puntos_seguridad: list[str]
    dependencias_explorer: list[str]


class PeticionAprenderLuau(BaseModel):
    titulo: str = Field(..., min_length=2)
    script_tipo: TipoScriptRoblox
    prompt: str = Field(..., min_length=3)
    codigo_luau: str = Field(..., min_length=5)
    notas: Optional[str] = None


# ==========================================
# FUNCIONES AUXILIARES
# ==========================================
def validar_api_key(x_api_key: str) -> str:
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Falta el encabezado x-api-key.",
        )

    # Permite una clave maestra de desarrollo opcional si se configura en entorno
    dev_key = os.environ.get("DEV_MASTER_KEY")
    if dev_key and x_api_key == dev_key:
        return x_api_key

    res = (
        supabase.table("api_keys")
        .select("api_key, activa")
        .eq("api_key", x_api_key)
        .limit(1)
        .execute()
    )
    if not res.data or not res.data[0].get("activa"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key inválida o inactiva.",
        )
    return x_api_key


def generar_embedding(texto: str) -> list[float]:
    emb = client_genai.models.embed_content(
        model=MODELO_EMBEDDING,
        contents=texto,
    )
    return emb.embeddings[0].values


def post_procesar_luau(codigo: str) -> tuple[str, list[str]]:
    """Reemplaza funciones legacy comunes y reporta advertencias estáticas rápidas."""
    advertencias: list[str] = []

    if re.search(r"(?<!task\.)\bwait\s*\(", codigo):
        codigo = re.sub(r"(?<!task\.)\bwait\s*\(", "task.wait(", codigo)
        advertencias.append("Se reemplazó wait() legacy por task.wait().")

    if re.search(r"(?<!task\.)\bspawn\s*\(", codigo):
        codigo = re.sub(r"(?<!task\.)\bspawn\s*\(", "task.spawn(", codigo)
        advertencias.append("Se reemplazó spawn() legacy por task.spawn().")

    if re.search(r"(?<!task\.)\bdelay\s*\(", codigo):
        codigo = re.sub(r"(?<!task\.)\bdelay\s*\(", "task.delay(", codigo)
        advertencias.append("Se reemplazó delay() legacy por task.delay().")

    for legacy_cls in ["BodyVelocity", "BodyPosition", "BodyGyro", "BodyForce"]:
        if legacy_cls in codigo:
            advertencias.append(f"Se detectó {legacy_cls} (física legacy); considera LinearVelocity o AlignPosition.")

    return codigo, advertencias


def construir_bloque_ejemplos(query_text: str, limite: int) -> str:
    vector = generar_embedding(query_text)
    res = supabase.rpc(
        "buscar_ejemplos_luau",
        {
            "query_embedding": vector,
            "match_threshold": 0.4,
            "match_count": limite,
        },
    ).execute()

    if not res.data:
        return "No hay ejemplos previos similares en la base de datos."

    partes = []
    for idx, item in enumerate(res.data, start=1):
        partes.append(
            f"--- Ejemplo {idx}: {item['titulo']} ({item['script_tipo']}) ---\n"
            f"Pedido: {item['prompt']}\n"
            f"Notas: {item.get('notas') or 'N/A'}\n"
            f"Código Luau:\n{item['codigo_luau']}"
        )
    return "\n\n".join(partes)


# ==========================================
# ENDPOINTS
# ==========================================
@app.get("/health")
def health_check():
    return {"status": "ok", "servicio": NOMBRE_API, "modelo": MODELO_LLM}


@app.post("/v1/luau/generar")
def generar_luau(
    peticion: PeticionGenerarLuau,
    x_api_key: str = Header(default=""),
):
    inicio = time.perf_counter()
    clave_valida = validar_api_key(x_api_key)

    contexto_ejemplos = ""
    if peticion.usar_ejemplos_db:
        try:
            contexto_ejemplos = construir_bloque_ejemplos(
                f"{peticion.script_tipo}: {peticion.prompt}",
                peticion.limite_ejemplos,
            )
        except Exception as exc:
            contexto_ejemplos = f"No se pudieron cargar ejemplos desde Supabase ({exc})."

    prompt_usuario = f"""
Genera código Luau especializado para Roblox con estas especificaciones:
- Tipo de script requerido: {peticion.script_tipo}
- Ubicación sugerida en Explorer: {peticion.ubicacion_sugerida}
- Requerimiento: {peticion.prompt}

Ejemplos de referencia internos:
{contexto_ejemplos}
"""

    response = client_genai.models.generate_content(
        model=MODELO_LLM,
        contents=prompt_usuario,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION_LUAU,
            temperature=0.15,
            response_mime_type="application/json",
            response_schema=RespuestaEstructuradaLuau,
        ),
    )

    try:
        datos_salida = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"El modelo devolvió un JSON inválido: {exc}",
        )

    codigo_limpio, advertencias_estaticas = post_procesar_luau(datos_salida["codigo_luau"])
    datos_salida["codigo_luau"] = codigo_limpio

    latencia_ms = int((time.perf_counter() - inicio) * 1000)

    # Guardar log en Supabase
    try:
        supabase.table("luau_logs").insert(
            {
                "api_key": clave_valida,
                "script_tipo": peticion.script_tipo,
                "prompt": peticion.prompt,
                "respuesta_json": datos_salida,
                "latencia_ms": latencia_ms,
            }
        ).execute()
    except Exception:
        pass

    return {
        "servicio": NOMBRE_API,
        "latencia_ms": latencia_ms,
        "advertencias_estaticas": advertencias_estaticas,
        "resultado": datos_salida,
    }


@app.post("/v1/luau/aprender", status_code=status.HTTP_201_CREATED)
def aprender_ejemplo_luau(
    ejemplo: PeticionAprenderLuau,
    x_api_key: str = Header(default=""),
):
    """Permite alimentar tu base de Supabase con scripts Luau probados en Roblox Studio."""
    validar_api_key(x_api_key)

    codigo_limpio, _ = post_procesar_luau(ejemplo.codigo_luau)
    texto_embedding = f"{ejemplo.script_tipo} | {ejemplo.titulo} | {ejemplo.prompt} | {ejemplo.notas or ''}"
    vector = generar_embedding(texto_embedding)

    ins = (
        supabase.table("luau_ejemplos")
        .insert(
            {
                "titulo": ejemplo.titulo,
                "script_tipo": ejemplo.script_tipo,
                "prompt": ejemplo.prompt,
                "codigo_luau": codigo_limpio,
                "notas": ejemplo.notas,
                "embedding": vector,
            }
        )
        .execute()
    )

    return {
        "servicio": NOMBRE_API,
        "mensaje": "Ejemplo Luau guardado y vectorizado en Supabase.",
        "registro": ins.data[0] if ins.data else None,
    }
