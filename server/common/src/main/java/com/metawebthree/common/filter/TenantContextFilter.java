package com.metawebthree.common.filter;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.context.TenantContext;
import jakarta.servlet.Filter;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.ServletRequest;
import jakarta.servlet.ServletResponse;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.core.annotation.Order;
import org.springframework.util.StringUtils;

import java.io.IOException;

@Order(-40)
public class TenantContextFilter implements Filter {

    @Override
    public void doFilter(ServletRequest request, ServletResponse response, FilterChain chain)
            throws IOException, ServletException {
        HttpServletRequest httpRequest = (HttpServletRequest) request;
        HttpServletResponse httpResponse = (HttpServletResponse) response;
        try {
            String tenantIdStr = httpRequest.getHeader(HeaderConstants.TENANT_ID);
            if (StringUtils.hasText(tenantIdStr)) {
                try {
                    long tenantId = Long.parseLong(tenantIdStr.trim());
                    if (tenantId <= 0) {
                        httpResponse.sendError(HttpServletResponse.SC_BAD_REQUEST, "Invalid tenant identifier");
                        return;
                    }
                    TenantContext.setTenantId(tenantId);
                } catch (NumberFormatException exception) {
                    httpResponse.sendError(HttpServletResponse.SC_BAD_REQUEST, "Invalid tenant identifier");
                    return;
                }
            }
            chain.doFilter(request, response);
        } finally {
            TenantContext.clear();
        }
    }
}
