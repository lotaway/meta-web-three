package com.metawebthree.payment.interfaces.web;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.payment.application.PaymentService;
import io.swagger.v3.oas.annotations.Operation;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.web.bind.annotation.*;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;

import jakarta.servlet.http.HttpServletRequest;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

@RestController
@RequestMapping("/pay")
@RequiredArgsConstructor
@Slf4j
public class PayController {

    private final PaymentService paymentService;

    @PostMapping("/wechat/params")
    public ApiResponse<Map<String, String>> getWechatParams(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody Map<String, Long> body) {
        
        Long orderId = body.get("orderId");
        if (orderId == null) {
            return ApiResponse.error(ResponseStatus.PARAM_MISSING_ERROR);
        }
        
        try {
            Map<String, String> params = paymentService.getWechatPayParams(orderId, userId);
            return ApiResponse.success(params);
        } catch (Exception e) {
            log.error("Get wechat params failed", e);
            return ApiResponse.error(ResponseStatus.SYSTEM_ERROR);
        }
    }

    @PostMapping("/alipay/params")
    public ApiResponse<Map<String, String>> getAlipayParams(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody Map<String, Long> body) {
        
        Long orderId = body.get("orderId");
        if (orderId == null) {
            return ApiResponse.error(ResponseStatus.PARAM_MISSING_ERROR);
        }
        
        try {
            Map<String, String> params = paymentService.getAlipayParams(orderId, userId);
            return ApiResponse.success(params);
        } catch (Exception e) {
            log.error("Get alipay params failed", e);
            return ApiResponse.error(ResponseStatus.SYSTEM_ERROR);
        }
    }

    @PostMapping("/stripe/params")
    public ApiResponse<Map<String, String>> getStripeParams(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody Map<String, Long> body) {
        
        Long orderId = body.get("orderId");
        if (orderId == null) {
            return ApiResponse.error(ResponseStatus.PARAM_MISSING_ERROR);
        }
        
        try {
            Map<String, String> params = paymentService.getStripeParams(orderId, userId);
            return ApiResponse.success(params);
        } catch (Exception e) {
            log.error("Get stripe params failed", e);
            return ApiResponse.error(ResponseStatus.SYSTEM_ERROR);
        }
    }

    @PostMapping("/verify")
    public ApiResponse<Map<String, Object>> verifyPayment(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody Map<String, String> body) {
        
        String orderId = body.get("orderId");
        String transactionId = body.get("transactionId");
        String paymentMethod = body.get("paymentMethod");

        if (orderId == null) {
            return ApiResponse.error(ResponseStatus.PARAM_MISSING_ERROR);
        }

        try {
            boolean valid;
            if ("wechat".equalsIgnoreCase(paymentMethod)) {
                valid = paymentService.verifyWechatPayment(Long.valueOf(orderId), userId);
            } else if ("stripe".equalsIgnoreCase(paymentMethod)) {
                valid = paymentService.verifyStripePayment(Long.valueOf(orderId), transactionId, userId);
            } else if ((paymentMethod == null || "alipay".equalsIgnoreCase(paymentMethod))
                    && transactionId != null && !transactionId.isBlank()) {
                valid = paymentService.verifyPayment(orderId, transactionId, userId);
            } else {
                valid = false;
            }
            return ApiResponse.success(Map.of("valid", valid));
        } catch (Exception e) {
            log.error("Verify payment failed", e);
            return ApiResponse.error(ResponseStatus.SYSTEM_ERROR);
        }
    }

    @GetMapping("/alipay/query")
    public ApiResponse<Map<String, Object>> queryAlipayStatus(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestParam String outTradeNo) {
        
        if (outTradeNo == null) {
            return ApiResponse.error(ResponseStatus.PARAM_MISSING_ERROR);
        }

        try {
            Map<String, Object> result = paymentService.queryAlipayStatus(outTradeNo, userId);
            return ApiResponse.success(result);
        } catch (Exception e) {
            log.error("Query alipay status failed", e);
            return ApiResponse.error(ResponseStatus.SYSTEM_ERROR);
        }
    }

    @PostMapping("/wechat/callback")
    public ResponseEntity<Map<String, String>> wechatCallback(HttpServletRequest request) {
        try {
            String rawBody = new String(request.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            Map<String, String> headers = new HashMap<>();
            headers.put("Wechatpay-Serial", request.getHeader("Wechatpay-Serial"));
            headers.put("Wechatpay-Nonce", request.getHeader("Wechatpay-Nonce"));
            headers.put("Wechatpay-Signature", request.getHeader("Wechatpay-Signature"));
            headers.put("Wechatpay-Timestamp", request.getHeader("Wechatpay-Timestamp"));
            headers.put("Wechatpay-Signature-Type", request.getHeader("Wechatpay-Signature-Type"));
            String result = paymentService.handleWechatCallback(headers, rawBody);
            if ("success".equals(result)) {
                return ResponseEntity.ok(Map.of("code", "SUCCESS", "message", "成功"));
            }
            if ("invalid".equals(result)) {
                return ResponseEntity.status(HttpStatus.UNAUTHORIZED)
                        .body(Map.of("code", "FAIL", "message", "支付通知签名无效"));
            }
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(Map.of("code", "FAIL", "message", "支付通知处理失败"));
        } catch (Exception e) {
            log.error("WeChat callback processing failed", e);
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(Map.of("code", "FAIL", "message", "支付通知处理失败"));
        }
    }

    /**
     * 支付宝异步回调接口
     * 必须为POST请求
     * 支付宝文档：https://opendocs.alipay.com/open/270/105902
     */
    @Operation(summary = "支付宝异步回调", description = "处理支付宝支付异步通知回调")
    @PostMapping("/alipay/callback")
    public String alipayCallback(HttpServletRequest request) {
        // 获取所有请求参数
        Map<String, String> params = new HashMap<>();
        Map<String, String[]> requestParams = request.getParameterMap();
        for (String name : requestParams.keySet()) {
            params.put(name, request.getParameter(name));
        }
        
        log.info("Alipay callback received");
        
        try {
            String result = paymentService.handleAlipayCallback(params);
            return result;
        } catch (Exception e) {
            log.error("Alipay callback processing failed", e);
            return "failure";
        }
    }
}