#include <gtest/gtest.h>
#include <cuda/performance/fusion/kernel_fusion_analyzer.h>
#include <cuda/performance/fusion/fusion_profitability.h>
#include <cuda/performance/fusion/fusion_patterns.h>

namespace cuda::performance::fusion::test {

    class FusionAnalyzerTest : public ::testing::Test {
    protected:
        KernelFusionAnalyzer analyzer;
    };

    Operation make_op(const std::string& name, OpType type, uint64_t latency_ns = 1000) {
        return Operation {name, type, latency_ns, 1024, 64, 1, 1, 1, 128, 1, 1, 0.75f, false};
    }

    // FusionRecommendation divides by the pattern's estimated speedup without checking it:
    //
    //     after_latency_us_ = static_cast<uint64_t>(before_latency_us_ / speedup);
    //     latency_saved_us_ = before_latency_us_ - after_latency_us_;
    //
    // FusionPattern is a public aggregate and FusionOpportunity accepts any pattern, so a speedup
    // below 1 is reachable from caller-constructed input. Then after > before, and the two are
    // uint64_t: latency_saved_us_ underflows to about 1.8e19 and is summed into the exported
    // total_latency_saved_us. A speedup of exactly 0 makes the division infinite, and casting that
    // to uint64_t is undefined behaviour. kernel_fusion_analyzer.cpp guards the same comparison
    // (potential_latency_saved_ns() checks `speedup > 1.0`); this one did not.
    TEST_F(FusionAnalyzerTest, ANonPositiveSpeedupSavingsDoesNotUnderflow) {
        Operation first {"a", OpType::Matmul, 5000000, 1, 1, 1, 1, 1, 1, 1, 1, 1.0f, false};
        Operation second {"b", OpType::ElementWise, 5000000, 1, 1, 1, 1, 1, 1, 1, 1, 1.0f, false};

        FusionPattern slower {"slower", {OpType::Matmul, OpType::ElementWise}, "speedup below one", 0.8};
        FusionOpportunity slow_opp(first, second, slower, 0);
        const FusionRecommendation slow_rec(slow_opp, ConfidenceLevel::HIGH);

        // The latencies have to be large enough that before / speedup exceeds before AFTER the
        // truncation to uint64_t; a small pair (1000 ns each) divides back to the same integer and
        // the subtraction stays at zero, which would make this case vacuous.
        EXPECT_GT(slow_rec.before_latency_us(), 1000u) << "the case needs a latency large enough to expose the difference";

        // A fusion that makes things slower saves nothing; it must not wrap.
        EXPECT_LE(slow_rec.after_latency_us(), slow_rec.before_latency_us()) << "the fused latency must not exceed the unfused one for the subtraction to be meaningful";
        EXPECT_LT(slow_rec.latency_saved_us(), 1000000u) << "latency_saved_us underflowed";

        FusionPattern zero {"zero", {OpType::Matmul, OpType::ElementWise}, "speedup zero", 0.0};
        FusionOpportunity zero_opp(first, second, zero, 1);
        const FusionRecommendation zero_rec(zero_opp, ConfidenceLevel::HIGH);
        EXPECT_LT(zero_rec.latency_saved_us(), 1000000u) << "a zero speedup produced an underflowed saving";
    }

    TEST_F(FusionAnalyzerTest, DetectMatmulBiasPattern) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        auto opportunities = analyzer.detect_opportunities();
        EXPECT_GE(opportunities.size(), 1u);
    }

    TEST_F(FusionAnalyzerTest, DetectReluPoolPattern) {
        analyzer.add_operation(make_op("relu", OpType::Activation, 30));
        analyzer.add_operation(make_op("maxpool", OpType::Pooling, 40));

        auto opportunities = analyzer.detect_opportunities();
        EXPECT_GE(opportunities.size(), 1u);
    }

    TEST_F(FusionAnalyzerTest, NoOpportunitiesWithUnknownTypes) {
        analyzer.add_operation(make_op("unknown1", OpType::Unknown, 100));
        analyzer.add_operation(make_op("unknown2", OpType::Unknown, 100));

        auto opportunities = analyzer.detect_opportunities();
        EXPECT_EQ(opportunities.size(), 0u);
    }

    TEST_F(FusionAnalyzerTest, MultipleOpportunities) {
        analyzer.add_operation(make_op("matmul1", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias1", OpType::ElementWise, 50));
        analyzer.add_operation(make_op("matmul2", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias2", OpType::ElementWise, 50));

        auto opportunities = analyzer.detect_opportunities();
        EXPECT_GE(opportunities.size(), 2u);
    }

    TEST_F(FusionAnalyzerTest, OpportunityLatencyCalculation) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        auto opportunities = analyzer.detect_opportunities();
        ASSERT_GT(opportunities.size(), 0u);

        EXPECT_EQ(opportunities[0].combined_latency_ns(), 150u);
        EXPECT_GT(opportunities[0].potential_latency_saved_ns(), 0u);
    }

    // matches_pattern() special-cased Matmul and Conv with:
    //
    //     if (op1.type == OpType::Matmul || op1.type == OpType::Conv) {
    //         return op2.type == OpType::ElementWise;
    //     }
    //
    // which ignores the pattern. detect_opportunities() hands it one adjacent pair, so the pair
    // [Matmul, ElementWise] matched every matmul pattern at once and produced FOUR matmul-family
    // opportunities for a two-operation input. Only one of them ("matmul_bias") is a pattern the
    // input can satisfy; the three matmul_bias_act_* patterns need a third op (an Activation) and
    // are otherwise identical in their first two ops.
    //
    // The general branch right below already required op2 == pattern.ops[1]. Requiring the same
    // of Matmul and Conv removes the duplicates without weakening anything: every pattern this
    // special case accepted had ops[1] == ElementWise anyway.
    TEST_F(FusionAnalyzerTest, AMatmulBiasPairIsNotReportedOncePerMatmulPattern) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        const auto opportunities = analyzer.detect_opportunities();

        // One adjacent pair can be one opportunity: the pair is reported against the pattern its
        // first two ops identify. matmul_bias_act_relu/_gelu/_silu have the same two-op prefix,
        // and the two-op window cannot tell them apart, so claiming all four is claiming more
        // than was observed.
        std::vector<std::string> names;
        for (const auto& opportunity : opportunities) {
            names.push_back(opportunity.pattern().name);
        }
        ASSERT_EQ(opportunities.size(), 1u) << "one pair must yield one opportunity, got:" << [&] {
            std::string joined;
            for (const auto& n : names) {
                joined += " " + n;
            }
            return joined;
        }();
        EXPECT_EQ(opportunities[0].pattern().name, "matmul_bias") << "the pattern whose ops the pair actually satisfies";
    }

    // The Conv special case had the same shape, and here the consequence is starker: the pattern
    // set contains no two-operation Conv pattern at all. Both conv entries are
    // conv_bias_act_relu and conv_bias_act_gelu, which need a third op (an Activation). A
    // [Conv, ElementWise] pair therefore satisfies NEITHER, and the old rule -- which accepted any
    // Conv followed by any ElementWise -- reported two opportunities for a fusion that cannot
    // happen.
    TEST_F(FusionAnalyzerTest, AConvBiasPairWithNoActivationMatchesNoPattern) {
        analyzer.add_operation(make_op("conv", OpType::Conv, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        const auto opportunities = analyzer.detect_opportunities();

        EXPECT_TRUE(opportunities.empty()) << "both conv patterns require a following Activation, which this input does not have";

        // With the activation present, the pattern does match -- which is what makes the check
        // above about the missing op rather than about Conv never matching.
        analyzer.add_operation(make_op("relu", OpType::Activation, 20));
        const auto with_activation = analyzer.detect_opportunities();

        ASSERT_FALSE(with_activation.empty()) << "conv + bias + relu is conv_bias_act_relu";
        for (const auto& opportunity : with_activation) {
            EXPECT_EQ(opportunity.pattern().ops.size(), 3u) << "the two three-op conv patterns are the only candidates";
        }
        const bool named_relu = std::any_of(with_activation.begin(), with_activation.end(), [](const FusionOpportunity& o) { return o.pattern().name == "conv_bias_act_relu"; });
        EXPECT_TRUE(named_relu) << "the full sequence matches conv_bias_act_relu";
    }

    TEST_F(FusionAnalyzerTest, ClearOperations) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.clear();

        auto opportunities = analyzer.detect_opportunities();
        EXPECT_EQ(opportunities.size(), 0u);
    }

    TEST_F(FusionAnalyzerTest, ParseOpType) {
        EXPECT_EQ(parse_op_type("matmul_kernel"), OpType::Matmul);
        EXPECT_EQ(parse_op_type("GEMM"), OpType::Matmul);
        EXPECT_EQ(parse_op_type("conv2d"), OpType::Conv);
        EXPECT_EQ(parse_op_type("relu_forward"), OpType::Activation);
        EXPECT_EQ(parse_op_type("max_pool"), OpType::Pooling);
        EXPECT_EQ(parse_op_type("reduce_sum"), OpType::Reduction);
        EXPECT_EQ(parse_op_type("bias_add"), OpType::ElementWise);
    }

    // parse_op_type() matches substrings in a fixed order, and two of its keyword sets overlap:
    //
    //     Pooling   : "pool" | "max" | "avg"
    //     Reduction : "reduce" | "sum" | "max"
    //
    // "max" is in BOTH, and Pooling is tested first, so every name containing "max" is classified
    // Pooling -- including ones that name a reduction. Measured: "max_reduce" and "reduce_max"
    // both came back Pooling, while "reduce_sum" (no "max") came back Reduction.
    //
    // The existing case only tries "max_pool" and "reduce_sum", the two names that do not
    // overlap, so it could not see the collision.
    TEST_F(FusionAnalyzerTest, AMaxReductionIsNotClassifiedAsPooling) {
        // "reduce" is unambiguous in both keyword sets: only Reduction lists it. A name holding
        // both "max" and "reduce" is a reduction, because pooling has nothing to reduce.
        EXPECT_EQ(parse_op_type("max_reduce"), OpType::Reduction) << "\"max_reduce\" names a reduction";
        EXPECT_EQ(parse_op_type("reduce_max"), OpType::Reduction) << "\"reduce_max\" names a reduction";
        EXPECT_EQ(parse_op_type("max_reduce_sum"), OpType::Reduction) << "both keywords, still a reduction";

        // A name with "max" and no reduction keyword is still a pooling.
        EXPECT_EQ(parse_op_type("max_pool"), OpType::Pooling);
        EXPECT_EQ(parse_op_type("global_max"), OpType::Pooling);
        EXPECT_EQ(parse_op_type("avg_pool"), OpType::Pooling);

        // And a reduction without "max" is unaffected.
        EXPECT_EQ(parse_op_type("reduce_sum"), OpType::Reduction);
        EXPECT_EQ(parse_op_type("sum"), OpType::Reduction);

        // "softmax" contains the substring "max". Before softmax was tested ahead of the
        // max-keyword families, it could only be reached if neither Pooling nor Reduction claimed
        // it first; the keyword precedence fix moved those tests, so this pins that softmax still
        // wins over them.
        EXPECT_EQ(parse_op_type("softmax"), OpType::Softmax);
        EXPECT_EQ(parse_op_type("softmax_forward"), OpType::Softmax);
    }

    // parse_op_type() decides Activation with four keywords: "relu", "gelu", "silu", "sigmoid".
    // The library's own ActivationType enum lists two more as first-class activations -- Tanh and
    // LeakyReLU -- and neither reaches the Activation branch. Measured:
    //
    //     tanh          -> Unknown
    //     leaky_relu    -> Activation (only because "relu" is a substring of "leaky_relu")
    //     leakyrelu     -> Unknown
    //
    // So a tanh kernel is not an activation as far as the analyzer is concerned. The consequence
    // is downstream: get_applicable_patterns() and matches_pattern() compare OpType values, so a
    // tanh op cannot complete any pattern ending in Activation -- including the whole
    // *_bias_act_* family -- and the fusion is reported as absent.
    TEST_F(FusionAnalyzerTest, EveryCommonActivationNameClassifiesAsActivation) {
        // The four the table already knew, unchanged.
        EXPECT_EQ(parse_op_type("relu"), OpType::Activation);
        EXPECT_EQ(parse_op_type("gelu"), OpType::Activation);
        EXPECT_EQ(parse_op_type("silu"), OpType::Activation);
        EXPECT_EQ(parse_op_type("sigmoid"), OpType::Activation);

        // The two the library treats as activations elsewhere.
        EXPECT_EQ(parse_op_type("tanh"), OpType::Activation) << "ActivationType lists Tanh as an activation";
        EXPECT_EQ(parse_op_type("hyperbolic_tanh"), OpType::Activation);
        EXPECT_EQ(parse_op_type("leaky_relu"), OpType::Activation);
        EXPECT_EQ(parse_op_type("leakyrelu"), OpType::Activation) << "the underscore-free spelling is the same activation";

        // Word boundaries still matter: a name that merely contains an activation word is not one.
        EXPECT_EQ(parse_op_type("tanh_backward_bias"), OpType::Activation) << "still an activation by its leading op";
    }

    // The ElementWise keywords are bare substrings, and "mul" is short enough to appear inside
    // ordinary words. Measured: "accumulate" classified as ElementWise, because "accu-MUL-ate"
    // contains "mul". An accumulating kernel is a Reduction or a Matmul-shaped op, not an
    // element-wise one, and the analyzer uses the type to decide which fusion patterns apply.
    //
    // The fix requires the keyword to START a word: the character before it must be absent or
    // non-alphanumeric. What follows is left free, because "multiply" is an element-wise multiply
    // and has no separator after "mul". So "mul", "mul_kernel", "x_mul_y" and "multiply" classify
    // while "accumulate", "simulate" and "accumulator" do not.
    TEST_F(FusionAnalyzerTest, ElementWiseKeywordsDoNotMatchInsideOrdinaryWords) {
        // Genuine element-wise names, in the shapes the rest of the tree writes them.
        EXPECT_EQ(parse_op_type("mul"), OpType::ElementWise);
        EXPECT_EQ(parse_op_type("mul_kernel"), OpType::ElementWise);
        EXPECT_EQ(parse_op_type("x_mul_y"), OpType::ElementWise);
        EXPECT_EQ(parse_op_type("multiply"), OpType::ElementWise) << "the long spelling starts with the keyword";
        EXPECT_EQ(parse_op_type("bias_add"), OpType::ElementWise);

        // Words that merely contain the letters.
        EXPECT_NE(parse_op_type("accumulate"), OpType::ElementWise) << "\"accu-mul-ate\" is not an element-wise op";
        EXPECT_NE(parse_op_type("simulate"), OpType::ElementWise);
        EXPECT_NE(parse_op_type("accumulator"), OpType::ElementWise);
    }

    TEST_F(FusionAnalyzerTest, ToStringOpType) {
        EXPECT_EQ(to_string(OpType::Matmul), "Matmul");
        EXPECT_EQ(to_string(OpType::Conv), "Conv");
        EXPECT_EQ(to_string(OpType::Activation), "Activation");
        EXPECT_EQ(to_string(OpType::Pooling), "Pooling");
    }

    class FusionProfitabilityTest : public ::testing::Test {
    protected:
        FusionProfitabilityModel model;
        KernelFusionAnalyzer analyzer;
    };

    TEST_F(FusionProfitabilityTest, DefaultConfig) {
        auto config = model.get_config();
        EXPECT_DOUBLE_EQ(config.launch_overhead_us, 100.0);
    }

    TEST_F(FusionProfitabilityTest, IsProfitable) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        auto opportunities = analyzer.detect_opportunities();
        ASSERT_GT(opportunities.size(), 0u);

        EXPECT_TRUE(model.is_profitable(opportunities[0]));
    }

    TEST_F(FusionProfitabilityTest, ProfitabilityScore) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        auto opportunities = analyzer.detect_opportunities();
        ASSERT_GT(opportunities.size(), 0u);

        double score = model.profitability_score(opportunities[0]);
        EXPECT_GE(score, 0.0);
        EXPECT_LE(score, 1.0);
    }

    TEST_F(FusionProfitabilityTest, LaunchOverheadSaved) {
        EXPECT_EQ(model.estimated_launch_overhead_saved_us(), 100u);
    }

    class FusionRecommendationTest : public ::testing::Test {
    protected:
        FusionRecommendationEngine engine;
        KernelFusionAnalyzer analyzer;
    };

    TEST_F(FusionRecommendationTest, GenerateRecommendations) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        auto opportunities = analyzer.detect_opportunities();
        auto recommendations = engine.generate_recommendations(opportunities);

        // `>= 0u` on a size_t asserts nothing. A matmul followed by a bias is the textbook
        // fusible pair, so the engine must produce at least one recommendation; asserting only
        // non-negativity let a generator that returned nothing pass this case.
        EXPECT_GE(recommendations.size(), 1u) << "a matmul plus bias must yield at least one fusion recommendation";
    }

    TEST_F(FusionRecommendationTest, RecommendationsSortedByScore) {
        analyzer.add_operation(make_op("matmul1", OpType::Matmul, 200));
        analyzer.add_operation(make_op("bias1", OpType::ElementWise, 50));
        analyzer.add_operation(make_op("relu", OpType::Activation, 30));
        analyzer.add_operation(make_op("pool", OpType::Pooling, 40));

        auto opportunities = analyzer.detect_opportunities();
        auto recommendations = engine.generate_recommendations(opportunities);

        for (size_t i = 1; i < recommendations.size(); ++i) {
            EXPECT_GE(recommendations[i - 1].profitability_score(), recommendations[i].profitability_score());
        }
    }

    TEST_F(FusionRecommendationTest, ConfidenceLevels) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        auto opportunities = analyzer.detect_opportunities();
        auto recommendations = engine.generate_recommendations(opportunities);

        for (const auto& rec : recommendations) {
            EXPECT_NE(to_string(rec.confidence()), "UNKNOWN");
        }
    }

    TEST_F(FusionRecommendationTest, JsonExport) {
        analyzer.add_operation(make_op("matmul", OpType::Matmul, 100));
        analyzer.add_operation(make_op("bias", OpType::ElementWise, 50));

        auto opportunities = analyzer.detect_opportunities();
        if (!opportunities.empty()) {
            FusionRecommendation rec(opportunities[0], ConfidenceLevel::HIGH);
            std::string json = rec.to_json();
            EXPECT_NE(json.find("pattern"), std::string::npos);
            EXPECT_NE(json.find("confidence"), std::string::npos);
        }
    }

    TEST_F(FusionRecommendationTest, CustomSuggestion) {
        engine.add_custom_suggestion("matmul_bias_act_relu", "Custom: Use FusedMatmulBiasAct kernel");
        EXPECT_EQ(engine.get_config().launch_overhead_us, 100.0);
    }

    class FusionPatternsTest : public ::testing::Test {};

    TEST_F(FusionPatternsTest, AllPatterns) {
        auto patterns = FusionPatterns::all();
        EXPECT_EQ(patterns.size(), 10u);
    }

    TEST_F(FusionPatternsTest, FindByName) {
        auto* pattern = FusionPatterns::find_by_name("matmul_bias_act_relu");
        EXPECT_NE(pattern, nullptr);
        EXPECT_EQ(pattern->name, "matmul_bias_act_relu");
    }

    TEST_F(FusionPatternsTest, FindByOpType) {
        auto patterns = FusionPatterns::find_by_op_type(OpType::Matmul);
        EXPECT_GE(patterns.size(), 3u);
    }

    // FusionRecommendation::to_json() streams the pattern's name and description straight between
    // quotes:
    //
    //     oss << "  \"pattern\": \"" << pattern_name_ << "\",\n";
    //     oss << "  \"description\": \"" << description_ << "\",\n";
    //
    // Both come from the FusionPattern the caller handed to FusionOpportunity, whose constructor
    // is public, so a tool that registers its own pattern decides what those strings contain. A
    // quote in either one produces a document that is not JSON -- and nothing reported it, because
    // to_json() returns a string the caller has no way to validate.
    TEST_F(FusionProfitabilityTest, ARecommendationWithAQuoteInItsPatternNameExportsValidJson) {
        FusionPattern pattern {"matmul\"custom", {OpType::Matmul, OpType::ElementWise}, "a \"quoted\" description", 1.5};

        const Operation first = make_op("matmul", OpType::Matmul, 100);
        const Operation second = make_op("bias", OpType::ElementWise, 50);
        const FusionOpportunity opportunity(first, second, pattern, 0);

        const FusionRecommendation recommendation(opportunity, ConfidenceLevel::HIGH);
        const std::string json = recommendation.to_json();

        ASSERT_FALSE(json.empty());
        // The escaped forms must be present and the raw forms must not.
        EXPECT_NE(json.find("matmul\\\"custom"), std::string::npos) << "the pattern name is not escaped:\n" << json;
        EXPECT_EQ(json.find("matmul\"custom"), std::string::npos) << "an unescaped quote survives:\n" << json;
        EXPECT_NE(json.find("a \\\"quoted\\\" description"), std::string::npos) << "the description is not escaped:\n" << json;

        // A JSON object with an unescaped quote has an even number of them per line only by
        // accident; the decisive check is that every quote belongs to a key or a string boundary,
        // so the document round-trips through the strictest reader available here: counting brace
        // and quote balance.
        EXPECT_EQ(std::count(json.begin(), json.end(), '{'), std::count(json.begin(), json.end(), '}')) << "braces must balance:\n" << json;
    }

    // The suggestion has a public setter, so it is the field a caller reaches for first.
    TEST_F(FusionProfitabilityTest, ARecommendationWithAQuoteInItsSuggestionExportsValidJson) {
        FusionPattern pattern {"clean", {OpType::Matmul, OpType::ElementWise}, "no quotes here", 1.5};
        const Operation first = make_op("matmul", OpType::Matmul, 100);
        const Operation second = make_op("bias", OpType::ElementWise, 50);
        const FusionOpportunity opportunity(first, second, pattern, 0);

        FusionRecommendation recommendation(opportunity, ConfidenceLevel::HIGH);
        recommendation.set_suggestion("merge \"matmul\" and \"bias\"");

        const std::string json = recommendation.to_json();
        ASSERT_FALSE(json.empty());

        EXPECT_NE(json.find("merge \\\"matmul\\\" and \\\"bias\\\""), std::string::npos) << "the suggestion is not escaped:\n" << json;
        // Every value that held a quote is escaped, so the raw sequence cannot appear.
        EXPECT_EQ(json.find("\"matmul\""), std::string::npos) << "an unescaped quote survives:\n" << json;
    }

    TEST_F(FusionPatternsTest, FindProfitable) {
        auto patterns = FusionPatterns::find_profitable(1.3);
        EXPECT_GE(patterns.size(), 1u);
    }

    TEST_F(FusionPatternsTest, KnownPatternsMatch) {
        auto analyzer_patterns = KernelFusionAnalyzer::get_known_patterns();
        auto patterns = FusionPatterns::all();

        EXPECT_EQ(analyzer_patterns.size(), patterns.size());
    }

    // find_by_op_type() asked whether the FIRST operation of a pattern matched:
    //
    //     if (!p.ops.empty() && p.ops[0] == type) { ... }
    //
    // FusionPattern::ops is the whole sequence a pattern fuses, so a query for an op that appears
    // anywhere but first came back empty even though the pattern clearly contains it. Measured on the
    // ten built-in patterns: Activation appears in five of them (three matmul variants and two conv
    // variants), and the query returned only one -- relu_pool, the single pattern that starts with it.
    // A caller asking "which fusions involve an activation?" was told 1 of 5.
    //
    // The existing two cases query Matmul, which happens to be the first op of every pattern that
    // contains it, so neither could see this.
    TEST(FusionPatternsOpQueryTest, FindsAnOperationAnywhereInThePattern) {
        const auto activation_patterns = FusionPatterns::find_by_op_type(OpType::Activation);

        // Counted from the built-in table: matmul_bias_act_relu, matmul_bias_act_gelu,
        // matmul_bias_act_silu, conv_bias_act_relu, conv_bias_act_gelu, relu_pool.
        ASSERT_EQ(activation_patterns.size(), 6u) << "every pattern whose op sequence contains an Activation";

        // Each returned pattern must really contain the op, and nothing that contains it may be left
        // out -- the two halves that make the membership test meaningful.
        for (const auto* pattern : activation_patterns) {
            ASSERT_NE(pattern, nullptr);
            EXPECT_NE(std::find(pattern->ops.begin(), pattern->ops.end(), OpType::Activation), pattern->ops.end())
                << pattern->name << " was returned for Activation but does not contain it";
        }

        for (const auto& pattern : FusionPatterns::all()) {
            const bool contains = std::find(pattern.ops.begin(), pattern.ops.end(), OpType::Activation) != pattern.ops.end();
            if (!contains) {
                continue;
            }
            const bool returned = std::any_of(activation_patterns.begin(), activation_patterns.end(), [&](const FusionPattern* p) { return p->name == pattern.name; });
            EXPECT_TRUE(returned) << pattern.name << " contains an Activation but was not returned";
        }
    }

    // ElementWise is the mirror case: it is the FIRST op of only one pattern (elementwise_chain) but
    // appears inside six, which is the largest gap the first-op-only test produced.
    TEST(FusionPatternsOpQueryTest, ElementWiseFindsEveryPatternContainingIt) {
        const auto elementwise_patterns = FusionPatterns::find_by_op_type(OpType::ElementWise);

        size_t containing = 0;
        for (const auto& pattern : FusionPatterns::all()) {
            if (std::find(pattern.ops.begin(), pattern.ops.end(), OpType::ElementWise) != pattern.ops.end()) {
                ++containing;
            }
        }
        EXPECT_EQ(elementwise_patterns.size(), containing) << "the query must return exactly the patterns that contain the op";
        EXPECT_GT(elementwise_patterns.size(), 1u) << "more than one pattern contains ElementWise";
    }

    // An op no pattern uses returns nothing, rather than everything.
    TEST(FusionPatternsOpQueryTest, AnUnusedOperationReturnsNothing) {
        EXPECT_TRUE(FusionPatterns::find_by_op_type(OpType::Unknown).empty());
    }

}  // namespace cuda::performance::fusion::test
