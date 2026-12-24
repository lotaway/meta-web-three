package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Import;

import com.metawebthree.common.VO.PageConfigVO;
import com.metawebthree.common.utils.JwtUtil;
import com.metawebthree.common.utils.UserJwtUtil;

/**
 * Shared authentication helpers used by servlet services. Security-related
 * beans are on by default; only storage-facing beans require an opt-in.
 */
@AutoConfiguration
@ConditionalOnWebApplication
@Import({PageConfigVO.class, JwtUtil.class, UserJwtUtil.class})
public class CommonSecurityBeansAutoConfiguration {
}
