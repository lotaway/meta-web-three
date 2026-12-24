package com.metawebthree.common.security;

import com.metawebthree.common.dto.ApiResponse;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.springframework.http.ResponseEntity;

import java.lang.reflect.Array;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.Optional;

@Slf4j
@Aspect
@RequiredArgsConstructor
public class EncryptionAspect {

    private final EncryptionService encryptionService;

    @Around("@annotation(org.springframework.transaction.annotation.Transactional) && " +
            "(execution(* com.metawebthree..*.save*(..)) || " +
            "execution(* com.metawebthree..*.update*(..)) || " +
            "execution(* com.metawebthree..*.create*(..)))")
    public Object encryptBeforeSave(ProceedingJoinPoint joinPoint) throws Throwable {
        var visited = new IdentityHashMap<Object, Boolean>();
        for (Object arg : joinPoint.getArgs()) {
            process(arg, true, visited);
        }
        return joinPoint.proceed();
    }

    @Around("execution(* com.metawebthree..interfaces..*.*(..))")
    public Object decryptAfterQuery(ProceedingJoinPoint joinPoint) throws Throwable {
        Object result = joinPoint.proceed();
        process(result, false, new IdentityHashMap<>());
        return result;
    }

    private void process(Object value, boolean encrypt, IdentityHashMap<Object, Boolean> visited) {
        if (value == null || isSimpleValue(value) || visited.put(value, Boolean.TRUE) != null) return;

        if (value instanceof Iterable<?> iterable) {
            iterable.forEach(item -> process(item, encrypt, visited));
            return;
        }

        if (value instanceof Map<?, ?> map) {
            map.values().forEach(item -> process(item, encrypt, visited));
            return;
        }

        if (value instanceof Optional<?> optional) {
            optional.ifPresent(item -> process(item, encrypt, visited));
            return;
        }

        if (value.getClass().isArray()) {
            for (int i = 0; i < Array.getLength(value); i++) {
                process(Array.get(value, i), encrypt, visited);
            }
            return;
        }

        if (value instanceof ApiResponse<?> response) {
            process(response.getData(), encrypt, visited);
            return;
        }

        Object records = invokeGetter(value, "getRecords");
        if (records != null) {
            process(records, encrypt, visited);
            return;
        }

        if (value instanceof ResponseEntity<?> response) {
            process(response.getBody(), encrypt, visited);
            return;
        }

        if (!value.getClass().getName().startsWith("com.metawebthree.")) return;
        processAnnotatedFields(value, encrypt, visited);
    }

    private Object invokeGetter(Object value, String name) {
        try {
            Method method = value.getClass().getMethod(name);
            if (method.getParameterCount() != 0) return null;
            return method.invoke(value);
        } catch (NoSuchMethodException e) {
            return null;
        } catch (Exception e) {
            throw new IllegalStateException("Unable to inspect encrypted response container", e);
        }
    }

    private boolean isSimpleValue(Object value) {
        return value instanceof CharSequence
                || value instanceof Number
                || value instanceof Boolean
                || value instanceof Character
                || value.getClass().isEnum()
                || value instanceof Class<?>;
    }

    private void processAnnotatedFields(Object value, boolean encrypt, IdentityHashMap<Object, Boolean> visited) {
        try {
            Class<?> type = value.getClass();
            while (type != null && type != Object.class) {
                for (Field field : type.getDeclaredFields()) {
                    EncryptField annotation = field.getAnnotation(EncryptField.class);
                    if (!field.trySetAccessible()) {
                        if (annotation != null && annotation.encrypt()) {
                            throw new IllegalAccessException("Cannot access encrypted field " + field.getName());
                        }
                        continue;
                    }
                    Object fieldValue = field.get(value);
                    if (annotation != null && annotation.encrypt()) {
                        if (fieldValue instanceof String text && !text.isEmpty()) {
                            field.set(value, encrypt
                                    ? encryptionService.encrypt(text)
                                    : encryptionService.decrypt(text));
                        }
                    } else if (fieldValue != null
                            && fieldValue.getClass().getName().startsWith("com.metawebthree.")) {
                        process(fieldValue, encrypt, visited);
                    }
                }
                type = type.getSuperclass();
            }
        } catch (Exception e) {
            log.error("Field {} processing failed for class {}", encrypt ? "encryption" : "decryption",
                    value.getClass().getName(), e);
            throw new IllegalStateException(encrypt ? "Field encryption failed" : "Field decryption failed", e);
        }
    }
}
