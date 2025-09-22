# -*- coding: utf-8 -*-
"""
Universidad Politecnica de Pachuca
Materia: Lenguajes y Autómatas
Alumno: Jesus David Aldana Cruces
Actividad: Resolución de sistemas de ecuaciones lineales mediante métodos numéricos en Python
"""

def es_diagonal_dominante(A):
    """
    Verifica si una matriz es diagonal dominante
    Una matriz es diagonal dominante si para cada fila, el valor absoluto
    del elemento diagonal es mayor que la suma de los valores absolutos
    de los demás elementos de esa fila.
    """
    n = len(A)
    for i in range(n):
        suma_no_diagonal = 0
        for j in range(n):
            if j != i:
                suma_no_diagonal += abs(A[i][j])
        
        if abs(A[i][i]) <= suma_no_diagonal:
            return False
    return True

def eliminacion_gauss(A, b):
    """
    Método de Eliminación de Gauss para resolver sistemas de ecuaciones
    Convierte la matriz a forma escalonada y luego aplica sustitución hacia atrás
    """
    n = len(A)
    
    # Crear matriz aumentada [A|b]
    M = []
    for i in range(n):
        fila = A[i][:]  # Copiar fila de A
        fila.append(b[i])  # Añadir elemento de b
        M.append(fila)
    
    # Fase de eliminación hacia adelante
    for k in range(n-1):
        # Pivoteo parcial (evitar división por cero)
        if abs(M[k][k]) < 1e-10:
            for i in range(k+1, n):
                if abs(M[i][k]) > abs(M[k][k]):
                    M[k], M[i] = M[i], M[k]  # Intercambiar filas
                    break
        
        for i in range(k+1, n):
            factor = M[i][k] / M[k][k]
            for j in range(k, n+1):
                M[i][j] -= factor * M[k][j]
    
    # Sustitución hacia atrás
    x = [0] * n
    for i in range(n-1, -1, -1):
        suma = 0
        for j in range(i+1, n):
            suma += M[i][j] * x[j]
        x[i] = (M[i][n] - suma) / M[i][i]
    
    return x

def gauss_jordan(A, b):
    """
    Método de Gauss-Jordan para resolver sistemas de ecuaciones
    Convierte la matriz a forma escalonada reducida (matriz identidad)
    """
    n = len(A)
    
    # Crear matriz aumentada [A|b]
    M = []
    for i in range(n):
        fila = A[i][:]  # Copiar fila de A
        fila.append(b[i])  # Añadir elemento de b
        M.append(fila)
    
    for k in range(n):
        # Pivoteo parcial
        if abs(M[k][k]) < 1e-10:
            for i in range(k+1, n):
                if abs(M[i][k]) > abs(M[k][k]):
                    M[k], M[i] = M[i], M[k]
                    break
        
        # Hacer el pivote igual a 1
        pivote = M[k][k]
        for j in range(k, n+1):
            M[k][j] /= pivote
        
        # Eliminación hacia arriba y abajo
        for i in range(n):
            if i != k:
                factor = M[i][k]
                for j in range(k, n+1):
                    M[i][j] -= factor * M[k][j]
    
    # Extraer solución (última columna)
    x = [M[i][n] for i in range(n)]
    return x

def jacobi(A, b, x0, tol=1e-6, max_iter=100):
    """
    Método iterativo de Jacobi
    Actualiza todas las variables simultáneamente en cada iteración
    """
    n = len(A)
    x = x0[:]  # Copiar vector inicial
    x_nuevo = [0] * n
    
    print("Iteración\tx\ty\tz\tError")
    print("-" * 50)
    
    for iteracion in range(max_iter):
        # Calcular nuevos valores para todas las variables
        for i in range(n):
            suma = 0
            for j in range(n):
                if j != i:
                    suma += A[i][j] * x[j]
            x_nuevo[i] = (b[i] - suma) / A[i][i]
        
        # Calcular error (norma infinito)
        error = max(abs(x_nuevo[i] - x[i]) for i in range(n))
        
        # Mostrar resultados de la iteración
        if n == 3:
            print(f"{iteracion+1}\t\t{x_nuevo[0]:.6f}\t{x_nuevo[1]:.6f}\t{x_nuevo[2]:.6f}\t{error:.6f}")
        else:
            print(f"{iteracion+1}\t\t{x_nuevo}\t{error:.6f}")
        
        # Verificar convergencia
        if error < tol:
            print(f"Convergencia alcanzada en {iteracion+1} iteraciones")
            break
        
        # Actualizar para siguiente iteración
        x = x_nuevo[:]
    
    else:
        print(f"Máximo número de iteraciones ({max_iter}) alcanzado")
    
    return x_nuevo

def gauss_seidel(A, b, x0, tol=1e-6, max_iter=100):
    """
    Método iterativo de Gauss-Seidel
    Actualiza las variables inmediatamente usando los valores más recientes
    """
    n = len(A)
    x = x0[:]  # Copiar vector inicial
    x_anterior = x0[:]
    
    print("Iteración\tx\ty\tz\tError")
    print("-" * 50)
    
    for iteracion in range(max_iter):
        x_anterior = x[:]  # Guardar valores anteriores
        
        # Actualizar cada variable secuencialmente
        for i in range(n):
            suma = 0
            # Usar valores ya actualizados (j < i)
            for j in range(i):
                suma += A[i][j] * x[j]
            # Usar valores no actualizados (j > i)
            for j in range(i+1, n):
                suma += A[i][j] * x_anterior[j]
            
            x[i] = (b[i] - suma) / A[i][i]
        
        # Calcular error (norma infinito)
        error = max(abs(x[i] - x_anterior[i]) for i in range(n))
        
        # Mostrar resultados de la iteración
        if n == 3:
            print(f"{iteracion+1}\t\t{x[0]:.6f}\t{x[1]:.6f}\t{x[2]:.6f}\t{error:.6f}")
        else:
            print(f"{iteracion+1}\t\t{x}\t{error:.6f}")
        
        # Verificar convergencia
        if error < tol:
            print(f"Convergencia alcanzada en {iteracion+1} iteraciones")
            break
    
    else:
        print(f"Máximo número de iteraciones ({max_iter}) alcanzado")
    
    return x

def calcular_residuo(A, b, x):
    """
    Calcula el residuo del sistema: r = b - A*x
    """
    n = len(A)
    residuo = [0] * n
    for i in range(n):
        suma = 0
        for j in range(n):
            suma += A[i][j] * x[j]
        residuo[i] = b[i] - suma
    return residuo

def norma_vectorial(v):
    """
    Calcula la norma Euclidiana de un vector
    """
    return sum(vi**2 for vi in v)**0.5

def mostrar_sistema(A, b, nombre="Sistema"):
    """
    Muestra el sistema de ecuaciones de forma legible
    """
    n = len(A)
    print(f"\n{nombre}:")
    for i in range(n):
        ecuacion = " + ".join([f"{A[i][j]}x{j+1}" for j in range(n)])
        print(f"{ecuacion} = {b[i]}")
    print(f"¿Es diagonal dominante? {es_diagonal_dominante(A)}")

def probar_metodo(metodo, A, b, nombre_metodo, x0=None):
    """
    Función auxiliar para probar cada método y mostrar resultados
    """
    print(f"\n{'='*60}")
    print(f"MÉTODO: {nombre_metodo}")
    print(f"{'='*60}")
    
    try:
        if x0 is not None:
            x = metodo(A, b, x0)
        else:
            x = metodo(A, b)
        
        print(f"Solución: {x}")
        
        # Calcular residuo
        residuo = calcular_residuo(A, b, x)
        norma_residuo = norma_vectorial(residuo)
        print(f"Residuo: {residuo}")
        print(f"Norma del residuo: {norma_residuo:.6e}")
        
        return x, norma_residuo
    
    except Exception as e:
        print(f"Error al aplicar {nombre_metodo}: {e}")
        return None, float('inf')

def main():
    """
    Función principal que prueba todos los métodos con diferentes sistemas
    """
    print("IMPLEMENTACIÓN DE MÉTODOS NUMÉRICOS PARA SISTEMAS DE ECUACIONES")
    print("=" * 70)
    
    # Sistema 1: Diagonal dominante (debería converger con métodos iterativos)
    A1 = [
        [4, 1, -1],
        [2, 5, 1],
        [1, 1, 3]
    ]
    b1 = [3, 6, 4]
    
    # Sistema 2: No diagonal dominante (puede no converger con métodos iterativos)
    A2 = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 10]
    ]
    b2 = [6, 15, 25]
    
    # Vector inicial para métodos iterativos
    x0 = [0, 0, 0]
    
    # Probar con Sistema 1 (diagonal dominante)
    mostrar_sistema(A1, b1, "SISTEMA 1 - DIAGONAL DOMINANTE")
    
    # Métodos directos
    probar_metodo(eliminacion_gauss, A1, b1, "ELIMINACIÓN DE GAUSS")
    probar_metodo(gauss_jordan, A1, b1, "GAUSS-JORDAN")
    
    # Métodos iterativos
    probar_metodo(jacobi, A1, b1, "JACOBI", x0)
    probar_metodo(gauss_seidel, A1, b1, "GAUSS-SEIDEL", x0)
    
    # Probar con Sistema 2 (no diagonal dominante)
    mostrar_sistema(A2, b2, "SISTEMA 2 - NO DIAGONAL DOMINANTE")
    
    # Métodos directos (siempre funcionan)
    probar_metodo(eliminacion_gauss, A2, b2, "ELIMINACIÓN DE GAUSS")
    probar_metodo(gauss_jordan, A2, b2, "GAUSS-JORDAN")
    
    # Métodos iterativos (pueden no converger)
    print("\nADVERTENCIA: El sistema 2 no es diagonal dominante.")
    print("Los métodos iterativos pueden no converger o hacerlo lentamente.")
    
    probar_metodo(jacobi, A2, b2, "JACOBI", x0)
    probar_metodo(gauss_seidel, A2, b2, "GAUSS-SEIDEL", x0)
    
    # Reflexión final
    print("\n" + "="*70)
    print("REFLEXIÓN SOBRE MÉTODOS DIRECTOS VS ITERATIVOS")
    print("="*70)
    print("MÉTODOS DIRECTOS (Gauss, Gauss-Jordan):")
    print("- Ventaja: Siempre encuentran solución exacta (en precisión numérica)")
    print("- Desventaja: Costo computacional alto para sistemas grandes")
    print("- Aplicación: Sistemas pequeños o medianos")
    
    print("\nMÉTODOS ITERATIVOS (Jacobi, Gauss-Seidel):")
    print("- Ventaja: Eficientes para sistemas grandes y dispersos")
    print("- Desventaja: Requieren condiciones como diagonal dominante")
    print("- Aplicación: Sistemas grandes donde la convergencia está garantizada")
    
    print("\nLa diagonal dominante es crucial para la convergencia de métodos iterativos.")

if __name__ == "__main__":
    main()