package com.metawebthree.common.security;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

@Target(ElementType.FIELD)
@Retention(RetentionPolicy.RUNTIME)
public @interface EncryptField {
    
    EncryptionType value() default EncryptionType.AES;

    boolean encrypt() default true;
}

enum EncryptionType {
    
    AES,

    RSA
}