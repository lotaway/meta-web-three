package com.metawebthree.finance.application.export;

import com.metawebthree.finance.application.query.FinancialReportQueryService;
import com.metawebthree.finance.domain.entity.Account;
import com.metawebthree.finance.domain.entity.AccountSubject;
import org.springframework.stereotype.Service;

import java.nio.charset.StandardCharsets;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Map;

@Service
public class FinancialReportExportService {

    private final FinancialReportQueryService reportQueryService;

    public FinancialReportExportService(FinancialReportQueryService reportQueryService) {
        this.reportQueryService = reportQueryService;
    }

    public byte[] exportBalanceSheet(LocalDateTime asOfDate) {
        Map<String, Object> report = reportQueryService.getBalanceSheet(asOfDate);
        StringBuilder csv = new StringBuilder("\uFEFF");
        appendRow(csv, "Report Date", report.get("reportDate"));
        appendRow(csv, "Total Assets", report.get("totalAssets"));
        appendRow(csv, "Total Liabilities", report.get("totalLiabilities"));
        appendRow(csv, "Total Equity", report.get("totalEquity"));
        appendAccounts(csv, "Assets", report.get("assets"));
        appendAccounts(csv, "Liabilities", report.get("liabilities"));
        return toBytes(csv);
    }

    public byte[] exportIncomeStatement(LocalDateTime startDate, LocalDateTime endDate) {
        Map<String, Object> report = reportQueryService.getIncomeStatement(startDate, endDate);
        StringBuilder csv = new StringBuilder("\uFEFF");
        appendRow(csv, "Start Date", report.get("startDate"));
        appendRow(csv, "End Date", report.get("endDate"));
        appendRow(csv, "Total Revenue", report.get("totalRevenue"));
        appendRow(csv, "Total Expenses", report.get("totalExpenses"));
        appendRow(csv, "Net Profit", report.get("netProfit"));
        appendSubjects(csv, "Revenue", report.get("revenueSubjects"));
        appendSubjects(csv, "Expenses", report.get("expenseSubjects"));
        return toBytes(csv);
    }

    public byte[] exportTrialBalance(LocalDateTime asOfDate) {
        Map<String, Object> report = reportQueryService.getTrialBalance(asOfDate);
        StringBuilder csv = new StringBuilder("\uFEFF");
        appendRow(csv, "Report Date", report.get("reportDate"));
        appendRow(csv, "Total Debit", report.get("totalDebit"));
        appendRow(csv, "Total Credit", report.get("totalCredit"));
        appendRow(csv, "Balanced", report.get("isBalanced"));
        appendSubjects(csv, "Subjects", report.get("subjects"));
        return toBytes(csv);
    }

    private void appendAccounts(StringBuilder csv, String title, Object value) {
        appendRow(csv, title);
        appendRow(csv, "Account No", "Account Name", "Type", "Balance", "Status");
        if (!(value instanceof List<?> accounts)) return;
        for (Object item : accounts) {
            if (item instanceof Account account) {
                appendRow(csv, account.getAccountNo(), account.getAccountName(), account.getType(),
                    account.getBalance(), account.getStatus());
            }
        }
    }

    private void appendSubjects(StringBuilder csv, String title, Object value) {
        appendRow(csv, title);
        appendRow(csv, "Subject Code", "Subject Name", "Direction", "Balance", "Status");
        if (!(value instanceof List<?> subjects)) return;
        for (Object item : subjects) {
            if (item instanceof AccountSubject subject) {
                appendRow(csv, subject.getSubjectCode(), subject.getSubjectName(), subject.getDirection(),
                    subject.getBalance(), subject.getStatus());
            }
        }
    }

    private void appendRow(StringBuilder csv, Object... values) {
        for (int index = 0; index < values.length; index++) {
            if (index > 0) csv.append(',');
            csv.append(csvCell(values[index]));
        }
        csv.append("\r\n");
    }

    private String csvCell(Object value) {
        if (value == null) return "";
        String text = value.toString();
        if (!text.contains(",") && !text.contains("\"") && !text.contains("\n") && !text.contains("\r")) return text;
        return "\"" + text.replace("\"", "\"\"") + "\"";
    }

    private byte[] toBytes(StringBuilder csv) {
        return csv.toString().getBytes(StandardCharsets.UTF_8);
    }
}
